/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Major contributors:
  Hongfu Huang: Initial implementation.
------------------------------------------------------------------------------*/

#include "fitness.cuh"
#include "gnep.cuh"
#include "parameters.cuh"
#include "structure.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/nep_io/nep_model_file.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#ifdef GNEP_TEST_DIAGNOSTICS
static void write_diagnostic_values(const char* filename, const float* values, const int count)
{
  FILE* output = my_fopen(filename, "w");
  for (int i = 0; i < count; ++i) {
    fprintf(output, "%.9e\n", values[i]);
  }
  fclose(output);
}

static void write_diagnostic_values(const char* filename, const std::vector<float>& values)
{
  write_diagnostic_values(filename, values.data(), static_cast<int>(values.size()));
}

static void write_diagnostic_values(const char* filename, const std::vector<double>& values)
{
  FILE* output = my_fopen(filename, "w");
  for (const double value : values) {
    fprintf(output, "%.17e\n", value);
  }
  fclose(output);
}
#endif

static __global__ void reduce_configuration_gradients(
  const int num_configurations,
  const int num_variables,
  const double* configuration_gradients,
  double* local_gradient)
{
  const int variable = threadIdx.x + blockIdx.x * blockDim.x;
  if (variable >= num_variables) {
    return;
  }
  double sum = 0.0;
  for (int configuration = 0; configuration < num_configurations; ++configuration) {
    sum += configuration_gradients[configuration * num_variables + variable];
  }
  local_gradient[variable] = sum;
}

Fitness::Fitness(Parameters& para, Adam* adam) : optimizer(adam)
{
  if (para.prediction == 0) {
    if (para.L_max < 2) {
      PRINT_INPUT_ERROR("gnep.in: format_version 1 requires l_max >= 2.");
    }
    for (int t = 0; t < para.num_types; ++t) {
      if (para.rc_angular[t] < 3.0f) {
        PRINT_INPUT_ERROR("gnep.in: format_version 1 requires angular cutoff >= 3 Angstrom.");
      }
    }
  }
  maximum_epochs = para.epoch;
  number_of_variables = para.number_of_variables;
  lr = para.lr;
  start_lr = para.start_lr;
  stop_lr = para.stop_lr;
  int deviceCount;
  CHECK(cudaGetDeviceCount(&deviceCount));

#ifdef GNEP_TEST_DIAGNOSTICS
  std::remove("gnep_diagnostic_shards.tsv");
#endif

  std::vector<Structure> structures_train;
  read_structures(true, para, structures_train);
  if (structures_train.empty()) {
    PRINT_INPUT_ERROR("train.xyz: expected at least one configuration.");
  }
  if (para.prediction == 0) {
    optimizer->initialize_parameters(para, structures_train);
  }
  num_batches = (structures_train.size() - 1) / para.batch_size + 1;
  maximum_steps = num_batches * maximum_epochs;
  printf("Number of devices = %d\n", deviceCount);
  printf("Number of batches = %d\n", num_batches);
  int batch_size_old = para.batch_size;
  para.batch_size = (structures_train.size() - 1) / num_batches + 1;
  if (batch_size_old != para.batch_size) {
    printf("Hello, I changed the batch_size from %d to %d.\n", batch_size_old, para.batch_size);
  }

  train_set.resize(num_batches);
  batch_indices.resize(num_batches);
  std::vector<GNEPDeviceCapacity> capacities(deviceCount);
  int count = 0;
  for (int batch_id = 0; batch_id < num_batches; ++batch_id) {
    const int batch_size_minimal = structures_train.size() / num_batches;
    const bool is_larger_batch =
      static_cast<size_t>(batch_id) < structures_train.size() % num_batches;
    const int batch_size = is_larger_batch ? batch_size_minimal + 1 : batch_size_minimal;
    count += batch_size;
    const int batch_begin = count - batch_size;
    const int active_devices = std::min(deviceCount, batch_size);
    GNEPTrainingBatch& batch = train_set[batch_id];
    batch.num_configurations = batch_size;
    batch.shards = std::vector<Dataset>(active_devices);
    batch.configuration_order.resize(batch_size);
    std::vector<std::vector<int>> configuration_indices(active_devices);
    if (active_devices > 1) {
      batch.output_structures.assign(
        structures_train.begin() + batch_begin, structures_train.begin() + count);
    }

    std::vector<int> ranked_indices(batch_size);
    for (int i = 0; i < batch_size; ++i) {
      ranked_indices[i] = batch_begin + i;
    }
    std::stable_sort(
      ranked_indices.begin(), ranked_indices.end(), [&](const int lhs, const int rhs) {
        if (structures_train[lhs].num_atom != structures_train[rhs].num_atom) {
          return structures_train[lhs].num_atom > structures_train[rhs].num_atom;
        }
        return lhs < rhs;
      });
    std::vector<int> atom_load(active_devices, 0);
    for (const int configuration_index : ranked_indices) {
      int target = 0;
      for (int device_id = 1; device_id < active_devices; ++device_id) {
        if (atom_load[device_id] < atom_load[target]) {
          target = device_id;
        }
      }
      configuration_indices[target].push_back(configuration_index);
      atom_load[target] += structures_train[configuration_index].num_atom;
    }
    for (int device_id = 0; device_id < active_devices; ++device_id) {
      std::sort(configuration_indices[device_id].begin(), configuration_indices[device_id].end());
#ifdef GNEP_TEST_DIAGNOSTICS
      FILE* shard_output = my_fopen("gnep_diagnostic_shards.tsv", "a");
      for (const int configuration_index : configuration_indices[device_id]) {
        fprintf(
          shard_output,
          "%d\t%d\t%d\t%d\n",
          batch_id,
          device_id,
          configuration_index,
          structures_train[configuration_index].num_atom);
      }
      fclose(shard_output);
#endif
    }

    printf("\nBatch %d:\n", batch_id);
    printf("Number of configurations = %d; active devices = %d.\n", batch_size, active_devices);
    for (int device_id = 0; device_id < active_devices; ++device_id) {
      print_line_1();
      printf(
        "Constructing shard on device %d: %zu configurations, %d atoms.\n",
        device_id,
        configuration_indices[device_id].size(),
        atom_load[device_id]);
      CHECK(cudaSetDevice(device_id));
      std::vector<Structure> shard_structures;
      shard_structures.reserve(configuration_indices[device_id].size());
      for (const int configuration_index : configuration_indices[device_id]) {
        batch.configuration_order[configuration_index - batch_begin] = {
          device_id, static_cast<int>(shard_structures.size())};
        shard_structures.push_back(structures_train[configuration_index]);
      }
      batch.shards[device_id].construct(
        para, shard_structures, true, 0, shard_structures.size(), device_id);
      const Dataset& shard = batch.shards[device_id];
      capacities[device_id].max_atoms = std::max(capacities[device_id].max_atoms, shard.N);
      capacities[device_id].max_training_atoms =
        std::max(capacities[device_id].max_training_atoms, shard.N);
      capacities[device_id].max_configurations =
        std::max(capacities[device_id].max_configurations, shard.Nc);
      capacities[device_id].max_radial_pairs =
        std::max(capacities[device_id].max_radial_pairs, shard.N * shard.max_NN_radial);
      capacities[device_id].max_angular_pairs =
        std::max(capacities[device_id].max_angular_pairs, shard.N * shard.max_NN_angular);
      print_line_2();
    }

    for (int configuration_index = batch_begin; configuration_index < count;
         ++configuration_index) {
      const Structure& structure = structures_train[configuration_index];
      batch.num_atoms += structure.num_atom;
      batch.virial_components += structure.has_virial ? 6 : 0;
    }
    int batch_max_radial_neighbors = 0;
    int batch_max_angular_neighbors = 0;
    for (const Dataset& shard : batch.shards) {
      batch_max_radial_neighbors = std::max(batch_max_radial_neighbors, shard.max_NN_radial);
      batch_max_angular_neighbors = std::max(batch_max_angular_neighbors, shard.max_NN_angular);
    }
    capacities[0].max_atoms = std::max(capacities[0].max_atoms, batch.num_atoms);
    capacities[0].max_radial_pairs =
      std::max(capacities[0].max_radial_pairs, batch.num_atoms * batch_max_radial_neighbors);
    capacities[0].max_angular_pairs =
      std::max(capacities[0].max_angular_pairs, batch.num_atoms * batch_max_angular_neighbors);
    batch_indices[batch_id] = batch_id;
  }

  std::vector<Structure> structures_test;
  has_test_set = read_structures(false, para, structures_test);
  if (has_test_set) {
    test_set = std::vector<Dataset>(1);
    print_line_1();
    printf("Constructing test_set on device 0.\n");
    CHECK(cudaSetDevice(0));
    test_set[0].construct(para, structures_test, false, 0, structures_test.size(), 0);
    capacities[0].max_atoms = std::max(capacities[0].max_atoms, test_set[0].N);
    capacities[0].max_radial_pairs =
      std::max(capacities[0].max_radial_pairs, test_set[0].N * test_set[0].max_NN_radial);
    capacities[0].max_angular_pairs =
      std::max(capacities[0].max_angular_pairs, test_set[0].N * test_set[0].max_NN_angular);
    print_line_2();
  }

  N = -1;
  int N_times_max_NN_radial = -1;
  int N_times_max_NN_angular = -1;
  max_NN_radial = -1;
  max_NN_angular = -1;

  if (has_test_set) {
    N = test_set[0].N;
    N_times_max_NN_radial = test_set[0].N * test_set[0].max_NN_radial;
    N_times_max_NN_angular = test_set[0].N * test_set[0].max_NN_angular;
    max_NN_radial = test_set[0].max_NN_radial;
    max_NN_angular = test_set[0].max_NN_angular;
  }
  for (int n = 0; n < num_batches; ++n) {
    GNEPTrainingBatch& batch = train_set[n];
    int batch_max_radial_neighbors = 0;
    int batch_max_angular_neighbors = 0;
    for (const Dataset& shard : batch.shards) {
      batch_max_radial_neighbors = std::max(batch_max_radial_neighbors, shard.max_NN_radial);
      batch_max_angular_neighbors = std::max(batch_max_angular_neighbors, shard.max_NN_angular);
    }
    if (batch.num_atoms > N) {
      N = batch.num_atoms;
    };
    if (batch.num_atoms * batch_max_radial_neighbors > N_times_max_NN_radial) {
      N_times_max_NN_radial = batch.num_atoms * batch_max_radial_neighbors;
    };
    if (batch.num_atoms * batch_max_angular_neighbors > N_times_max_NN_angular) {
      N_times_max_NN_angular = batch.num_atoms * batch_max_angular_neighbors;
    };

    if (batch_max_radial_neighbors > max_NN_radial) {
      max_NN_radial = batch_max_radial_neighbors;
    }
    if (batch_max_angular_neighbors > max_NN_angular) {
      max_NN_angular = batch_max_angular_neighbors;
    }
  }

  potential.reset(new GNEP(para, capacities));

  if (para.prediction == 0) {
    fid_loss_out = my_fopen("loss.out", "a");
  }
}

Fitness::~Fitness()
{
  if (fid_loss_out != NULL) {
    if (fclose(fid_loss_out) != 0) {
      PRINT_INPUT_ERROR("Failed to close loss.out.");
    }
  }
}

// GNEP groups descriptor coefficients by basis function, MD by ordered element pair.
template <typename Visit>
static void visit_descriptor_indices(const Parameters& para, Visit visit)
{
  const int pairs = para.num_types * para.num_types;
  int offset = para.number_of_variables_ann;
  for (int size :
       {(para.n_max_radial + 1) * (para.basis_size_radial + 1),
        (para.n_max_angular + 1) * (para.basis_size_angular + 1)}) {
    for (int pair = 0; pair < pairs; ++pair) {
      for (int k = 0; k < size; ++k) {
        visit(offset + k * pairs + pair);
      }
    }
    offset += pairs * size;
  }
}

static void read_gnep_model(Parameters& para, std::vector<float>& parameters)
{
  std::ifstream input("nep.txt");
  if (!input) {
    PRINT_INPUT_ERROR("Failed to open nep.txt.");
  }
  const auto header = get_tokens(input);
  if (!header.empty() && (header[0] == "nep5" || header[0] == "nep5_zbl")) {
    // Existing GNEP checkpoints store the training layout and an unused zero global bias.
    if (
      header.size() != para.elements.size() + 2 || header[1] != std::to_string(para.num_types) ||
      !std::equal(para.elements.begin(), para.elements.end(), header.begin() + 2) ||
      (header[0] == "nep5_zbl") != para.enable_zbl) {
      PRINT_INPUT_ERROR("nep.txt: NEP5 header disagrees with gnep.in.");
    }
    for (int i = 0; i < (para.enable_zbl ? 6 : 5); ++i) {
      if (get_tokens(input).empty()) {
        PRINT_INPUT_ERROR("nep.txt: incomplete NEP5 header.");
      }
    }
    for (int i = 0; i < para.number_of_variables; ++i) {
      if (i == para.number_of_variables_ann) {
        float bias;
        if (!(input >> bias) || bias != 0.0f) {
          PRINT_INPUT_ERROR("nep.txt: expected zero GNEP global bias.");
        }
      }
      if (!(input >> parameters[i]) || !std::isfinite(parameters[i])) {
        PRINT_INPUT_ERROR("nep.txt: invalid NEP5 parameter.");
      }
    }
    for (float& scale : para.q_scaler_cpu) {
      if (!(input >> scale) || !std::isfinite(scale)) {
        PRINT_INPUT_ERROR("nep.txt: invalid NEP5 q_scaler.");
      }
    }
    return;
  }

  input.clear();
  input.seekg(0);
  NEP_Model_File model;
  std::string error;
  if (!model.read(input, error)) {
    PRINT_INPUT_ERROR(("nep.txt: " + error).c_str());
  }
  if (
    model.name != "nep" || model.elements != para.elements ||
    model.num_neurons1 != para.num_neurons1 || model.n_max_radial != para.n_max_radial ||
    model.n_max_angular != para.n_max_angular || model.L_max != para.L_max ||
    model.layout.dim != para.dim || model.basis_size_radial != para.basis_size_radial ||
    model.basis_size_angular != para.basis_size_angular ||
    !std::equal(model.rc_radial.begin(), model.rc_radial.end(), para.rc_radial.begin()) ||
    !std::equal(model.rc_angular.begin(), model.rc_angular.end(), para.rc_angular.begin())) {
    PRINT_INPUT_ERROR("nep.txt: model, elements or descriptors disagree with gnep.in.");
  }
  if (
    model.enable_zbl != para.enable_zbl || model.flexible_zbl != para.flexible_zbl ||
    (model.enable_zbl && !model.flexible_zbl &&
     (model.zbl_rc_inner != para.zbl_rc_inner || model.zbl_rc_outer != para.zbl_rc_outer ||
      model.use_typewise_cutoff_zbl != para.use_typewise_cutoff_zbl ||
      (model.use_typewise_cutoff_zbl &&
       model.typewise_cutoff_zbl_factor != para.typewise_cutoff_zbl_factor))) ||
    model.zbl_parameters.size() > para.zbl_para.size() ||
    !std::equal(model.zbl_parameters.begin(), model.zbl_parameters.end(), para.zbl_para.begin())) {
    PRINT_INPUT_ERROR("nep.txt: ZBL settings disagree with gnep.in or zbl.in.");
  }
  const int weights = model.layout.number_of_variables_ann_1;
  const float global_bias = model.parameters[model.layout.number_of_variables_ann - 1];
  for (int t = 0; t < para.num_types; ++t) {
    float* network = parameters.data() + t * (weights + 1);
    std::copy_n(model.parameters.data() + t * weights, weights, network);
    const double bias = global_bias - model.energy_reference[t];
    if (std::abs(bias) > std::numeric_limits<float>::max()) {
      PRINT_INPUT_ERROR("nep.txt: energy_reference exceeds the GNEP bias range.");
    }
    network[weights] = static_cast<float>(bias);
  }
  int index = model.layout.number_of_variables_ann;
  visit_descriptor_indices(para, [&](int i) { parameters[i] = model.parameters[index++]; });
  para.q_scaler_cpu = model.q_scaler;
}

void Fitness::evaluate_batch(
  Parameters& para, float* parameters, GNEPTrainingBatch& batch, bool train)
{
  auto evaluate = [&](int device_id) {
    potential->find_force(
      para,
      parameters,
      train,
      batch.shards,
#ifdef USE_FIXED_SCALER
      false,
#else
      !train,
#endif
      true,
      device_id,
      1,
      batch.num_configurations,
      batch.num_atoms,
      batch.virial_components);
  };
  std::vector<std::thread> workers;
  for (int device_id = 1; device_id < static_cast<int>(batch.shards.size()); ++device_id) {
    workers.emplace_back(evaluate, device_id);
  }
  evaluate(0);
  for (auto& worker : workers) {
    worker.join();
  }
}

static void check_output(const char* filename)
{
  if (filename) {
    const std::string message = std::string("Failed to write ") + filename + ".";
    PRINT_INPUT_ERROR(message.c_str());
  }
}

void Fitness::compute(Parameters& para)
{
  print_line_1();
  if (para.prediction == 0) {
    printf("Started training.\n");
  } else {
    printf("Started predicting.\n");
  }
  print_line_2();

  int deviceCount;
  CHECK(cudaGetDeviceCount(&deviceCount));

  if (para.prediction == 0) {
    printf(
      "%-8s%-13s%-13s%-13s%-13s%-13s%-13s%-13s%-15s%-10s\n",
      "Epoch",
      "Total-Loss",
      "RMSE-E-Train",
      "RMSE-F-Train",
      "RMSE-V-Train",
      "RMSE-E-Test",
      "RMSE-F-Test",
      "RMSE-V-Test",
      "Learning-Rate",
      "Time(s)");

    float* parameters = optimizer->get_parameters();
#ifdef GNEP_TEST_DIAGNOSTICS
    write_diagnostic_values(
      "gnep_diagnostic_initial_parameters.txt", parameters, number_of_variables);
#endif
    for (int n = 0; n < num_batches; ++n) {
      GNEPTrainingBatch& batch = train_set[n];
      evaluate_batch(para, parameters, batch, false);
    }
    para.reduce_and_broadcast_scaler();
#ifdef GNEP_TEST_DIAGNOSTICS
    write_diagnostic_values("gnep_diagnostic_scaler.txt", para.q_scaler_cpu);
#endif
    double energy_squared_error = 0.0;
    double force_squared_error = 0.0;
    double virial_squared_error = 0.0;
    int count = 0;
    int count_force = 0;
    int count_virial = 0;
    int epoch = 0;
    std::chrono::steady_clock::time_point time_begin;
    float track_total_time = 0.0f;
    std::mt19937 shuffle_rng;
    if (para.is_seed_set) {
      shuffle_rng.seed(static_cast<unsigned int>(para.seed));
    } else {
      std::random_device rd;
      shuffle_rng.seed(rd());
    }
    std::vector<double> reduced_gradient(number_of_variables);
    std::vector<double> local_gradient(number_of_variables);
    std::vector<float> global_gradient(number_of_variables);
    std::thread writer;
    const char* failed_output = nullptr;
    auto finish_output = [&]() {
      if (writer.joinable()) {
        writer.join();
      }
      check_output(failed_output);
    };
    for (int step = 0; step < maximum_steps; ++step) {
      int batch_id = step % num_batches;
      if (batch_id == 0) {
        std::shuffle(batch_indices.begin(), batch_indices.end(), shuffle_rng);
        time_begin = std::chrono::steady_clock::now();
        energy_squared_error = 0.0;
        force_squared_error = 0.0;
        virial_squared_error = 0.0;
        count = 0;
        count_force = 0;
        count_virial = 0;
      }
      batch_id = batch_indices[batch_id];
      GNEPTrainingBatch& batch = train_set[batch_id];
      int Nc = batch.num_configurations;
      if (para.lr_restart_enable) {
        update_learning_rate_cos_restart(lr, step, num_batches, para);
      } else {
        update_learning_rate_cos(lr, step, num_batches, para.lr_shoulder);
      }
      const auto step_begin = std::chrono::steady_clock::now();
      evaluate_batch(para, parameters, batch, true);

      std::fill(reduced_gradient.begin(), reduced_gradient.end(), 0.0);
      for (int device_id = 0; device_id < static_cast<int>(batch.shards.size()); ++device_id) {
        Dataset& shard = batch.shards[device_id];
        shard.collect_errors(para, true);

        CHECK(cudaSetDevice(device_id));
        Gradients& gradients = potential->getGradients(device_id);
        const int reduction_block_size = 256;
        const int reduction_grid_size =
          (number_of_variables + reduction_block_size - 1) / reduction_block_size;
        reduce_configuration_gradients<<<reduction_grid_size, reduction_block_size>>>(
          shard.Nc, number_of_variables, gradients.grad_sum.data(), gradients.local_sum.data());
        GPU_CHECK_KERNEL
        gradients.local_sum.copy_to_host(local_gradient.data());
#ifdef GNEP_TEST_DIAGNOSTICS
        if (step == 0) {
          const std::string filename =
            "gnep_diagnostic_gradient_device" + std::to_string(device_id) + ".txt";
          write_diagnostic_values(filename.c_str(), local_gradient);
        }
#endif
        for (int variable = 0; variable < number_of_variables; ++variable) {
          reduced_gradient[variable] += local_gradient[variable];
        }
      }
      for (int variable = 0; variable < number_of_variables; ++variable) {
        global_gradient[variable] = static_cast<float>(reduced_gradient[variable]);
      }
#ifdef GNEP_TEST_DIAGNOSTICS
      if (step == 0) {
        write_diagnostic_values("gnep_diagnostic_global_gradient.txt", global_gradient);
      }
#endif

      // Reduce in the original batch order, independent of the load-balanced GPU shards.
      float energy_sum = 0.0f;
      float virial_sum = 0.0f;
      double force_sum = 0.0;
      for (const auto& configuration : batch.configuration_order) {
        const Dataset& shard = batch.shards[configuration.device];
        const int n = configuration.local;
        const float weight = shard.weight_cpu[n];
        energy_sum += weight * weight * shard.energy_error(n);
        force_sum += static_cast<double>(weight) * weight * shard.force_error(n);
        virial_sum += weight * weight * shard.virial_error(n);
      }
      const float mse_energy_train = energy_sum / Nc;
      const float mse_virial_train =
        batch.virial_components ? virial_sum / batch.virial_components : 0.0f;
#ifdef GNEP_TEST_DIAGNOSTICS
      if (step == 0) {
        const float mse_force_train = static_cast<float>(force_sum / (batch.num_atoms * 3.0));
        FILE* metrics = my_fopen("gnep_diagnostic_metrics.tsv", "w");
        fprintf(
          metrics,
          "global\t%d\t%d\t%d\t%.17e\t%.17e\t%.17e\n",
          batch.num_configurations,
          batch.num_atoms,
          batch.virial_components,
          mse_energy_train,
          mse_force_train,
          mse_virial_train);
        for (int device_id = 0; device_id < static_cast<int>(batch.shards.size()); ++device_id) {
          const Dataset& shard = batch.shards[device_id];
          fprintf(
            metrics,
            "device%d\t%d\t%d\t%d\n",
            device_id,
            shard.Nc,
            shard.N,
            shard.sum_virial_Nc * 6);
        }
        fclose(metrics);
      }
#endif
      // Keep the single-GPU rounding order when converting batch means back to epoch sums.
      energy_squared_error += mse_energy_train * Nc;
      force_squared_error += force_sum;
      virial_squared_error += mse_virial_train * (batch.virial_components / 6) * 6;
      count += Nc;
      count_force += batch.num_atoms * 3;
      count_virial += batch.virial_components;
      optimizer->update(lr, global_gradient);
#ifdef GNEP_TEST_DIAGNOSTICS
      if (step == 0) {
        write_diagnostic_values(
          "gnep_diagnostic_updated_parameters.txt", parameters, number_of_variables);
        std::vector<float> first_moment;
        std::vector<float> second_moment;
        optimizer->copy_moments_to_host(first_moment, second_moment);
        write_diagnostic_values("gnep_diagnostic_first_moment.txt", first_moment);
        write_diagnostic_values("gnep_diagnostic_second_moment.txt", second_moment);
      }
#endif
      const float step_seconds =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - step_begin).count();
      printf(
        "GNEP step %d: visible_gpus=%d active_gpus=%zu configurations=%d atoms=%d wall_time=%.6f "
        "s\n",
        step + 1,
        deviceCount,
        batch.shards.size(),
        batch.num_configurations,
        batch.num_atoms,
        step_seconds);

      if ((step + 1) % num_batches == 0) {
        float time_used =
          std::chrono::duration<float>(std::chrono::steady_clock::now() - time_begin).count();
        track_total_time += time_used;
        ++epoch;
        const bool report = epoch % para.output_interval == 0 || epoch == maximum_epochs;
        if (!report && epoch % 100 != 0) {
          continue;
        }
        float rmse_energy_train = sqrt(energy_squared_error / count);
        float rmse_force_train = sqrt(force_squared_error / count_force);
        float rmse_virial_train =
          count_virial > 0 ? sqrt(virial_squared_error / count_virial) : 0.0f;
        float total_loss_train = para.lambda_e * rmse_energy_train +
                                 para.lambda_f * rmse_force_train +
                                 para.lambda_v * rmse_virial_train;
        // Complete the previous checkpoint before publishing or reusing any host predictions.
        finish_output();
        if (!report) {
          write_snapshot(para, epoch, parameters);
          continue;
        }
        report_error(
          para,
          track_total_time,
          epoch,
          total_loss_train,
          rmse_energy_train,
          rmse_force_train,
          rmse_virial_train,
          lr,
          parameters);
        const bool training = epoch % (10LL * para.output_interval) == 0 ||
                              (para.output_interval > 1 && epoch == maximum_epochs);
        if (training) {
          predict(para, parameters);
        }
        // Only the host prediction arrays and this parameter snapshot belong to the writer.
        auto save = [this,
                     &failed_output,
                     training,
                     snapshot = std::vector<float>(parameters, parameters + number_of_variables)] {
          if (has_test_set) {
            failed_output = write_predictions(false);
          }
          if (!failed_output && training) {
            failed_output = write_predictions(true);
          }
          if (!failed_output && !Adam::output_parameters(snapshot)) {
            failed_output = "gnep.restart";
          }
        };
        if (has_test_set || training) {
          writer = std::thread(std::move(save));
        } else {
          save();
          check_output(failed_output);
        }
      }
    } // end of step loop
    finish_output();
  } else {
    std::vector<float> parameters(number_of_variables);
    read_gnep_model(para, parameters);
    CHECK(cudaSetDevice(0));
    para.q_scaler_gpu(0).copy_from_host(para.q_scaler_cpu.data());
    predict(para, parameters.data());
    check_output(write_predictions(true));
  }
}

void Fitness::update_learning_rate_cos(float& lr, int step, int num_batches, bool shoulder)
{
  const int warmup_epochs = 1;
  const int warmup_steps = warmup_epochs * num_batches;
  float progress, smooth_progress;
  if (step < warmup_steps) {
    progress = float(step) / warmup_steps;
    lr = stop_lr + progress * (start_lr - stop_lr);
    return;
  }
  progress = float(step - warmup_steps) / (maximum_steps - warmup_steps);
  smooth_progress = 0.5f * (1.0f + cosf(PI * progress));
  if (shoulder) {
    // Evaluate 1 - (1 - c)^2 without cancellation near the learning-rate floor.
    smooth_progress += smooth_progress * (1.0f - smooth_progress);
  }
  lr = stop_lr + (start_lr - stop_lr) * smooth_progress;
}

void Fitness::update_learning_rate_cos_restart(
  float& lr, int step, int num_batches, Parameters& para)
{
  const int warmup_epochs = para.lr_warmup_epochs;
  const int warmup_steps = warmup_epochs * num_batches;
  float progress, smooth_progress;
  if (step < warmup_steps) {
    progress = float(step) / warmup_steps;
    lr = stop_lr + progress * (start_lr - stop_lr);
    return;
  }
  const int initial_restart_period = para.lr_restart_initial_period_epochs * num_batches;
  const float period_factor = para.lr_restart_period_factor;
  const float decay_factor = para.lr_restart_decay_factor;

  int steps_since_warmup = step - warmup_steps;
  int total_steps = maximum_steps - warmup_steps;
  int current_cycle = 0;
  int cycle_start_step = 0;
  int cycle_length = initial_restart_period;

  int cumulative_steps = 0;
  while (cumulative_steps + cycle_length <= steps_since_warmup) {
    cumulative_steps += cycle_length;
    cycle_start_step = cumulative_steps;
    current_cycle++;
    cycle_length = int(initial_restart_period * powf(period_factor, current_cycle));
  }

  if (cumulative_steps + cycle_length > total_steps) {
    cycle_length = total_steps - cumulative_steps;
  }

  int steps_in_current_cycle = steps_since_warmup - cycle_start_step;
  float cycle_progress = float(steps_in_current_cycle) / cycle_length;

  float cycle_max_lr = start_lr * powf(decay_factor, current_cycle);
  if (cycle_max_lr < stop_lr)
    cycle_max_lr = stop_lr;

  smooth_progress = 0.5f * (1.0f + cosf(PI * cycle_progress));
  lr = stop_lr + (cycle_max_lr - stop_lr) * smooth_progress;
}

void Fitness::output(
  bool is_stress,
  int num_components,
  FILE* fid,
  float* prediction,
  float* reference,
  Dataset& dataset)
{
  for (int nc = 0; nc < dataset.Nc; ++nc) {
    for (int n = 0; n < num_components; ++n) {
      int offset = n * dataset.N + dataset.Na_sum_cpu[nc];
      float data_nc = 0.0f;
      for (int m = 0; m < dataset.Na_cpu[nc]; ++m) {
        data_nc += prediction[offset + m];
      }
      if (!is_stress) {
        fprintf(fid, "%g ", data_nc / dataset.Na_cpu[nc]);
      } else {
        fprintf(fid, "%g ", data_nc / dataset.structures[nc].volume * PRESSURE_UNIT_CONVERSION);
      }
    }
    for (int n = 0; n < num_components; ++n) {
      float ref_value = reference[n * dataset.Nc + nc];
      if (is_stress) {
        ref_value *= dataset.Na_cpu[nc] / dataset.structures[nc].volume * PRESSURE_UNIT_CONVERSION;
      }
      if (n == num_components - 1) {
        fprintf(fid, "%g\n", ref_value);
      } else {
        fprintf(fid, "%g ", ref_value);
      }
    }
  }
}

void Fitness::write_gnep_txt(FILE* fid_gnep, Parameters& para, float* parameters)
{
  fprintf(fid_gnep, "nep %d", para.num_types);
  for (const auto& element : para.elements) {
    fprintf(fid_gnep, " %s", element.c_str());
  }
  fprintf(fid_gnep, "\nformat_version 1\nmodel nep\n");
  if (para.enable_zbl) {
    if (para.flexible_zbl) {
      fprintf(fid_gnep, "zbl 0 0\n");
    } else if (para.use_typewise_cutoff_zbl) {
      fprintf(
        fid_gnep,
        "zbl %.9g %.9g %.9g\n",
        para.zbl_rc_inner,
        para.zbl_rc_outer,
        para.typewise_cutoff_zbl_factor);
    } else {
      fprintf(fid_gnep, "zbl %.9g %.9g\n", para.zbl_rc_inner, para.zbl_rc_outer);
    }
  }

  fprintf(fid_gnep, "cutoff");
  for (int t = 0; t < (para.has_multiple_cutoffs ? para.num_types : 1); ++t) {
    fprintf(fid_gnep, " %.9g %.9g", para.rc_radial[t], para.rc_angular[t]);
  }
  fprintf(fid_gnep, " %d %d\n", std::max(1, max_NN_radial), std::max(1, max_NN_angular));
  fprintf(fid_gnep, "n_max %d %d\n", para.n_max_radial, para.n_max_angular);
  fprintf(fid_gnep, "basis_size %d %d\n", para.basis_size_radial, para.basis_size_angular);
  fprintf(fid_gnep, "l_max %d 0 0\n", para.L_max);
  fprintf(fid_gnep, "ann %d 0\n", para.num_neurons1);

  // GNEP subtracts each element's bias; MD adds its energy reference.
  const int stride = para.number_of_variables_ann / para.num_types;
  fprintf(fid_gnep, "energy_reference");
  for (int t = 0; t < para.num_types; ++t) {
    fprintf(fid_gnep, " %.17g", -parameters[(t + 1) * stride - 1]);
  }
  fprintf(fid_gnep, "\n@ parameters %d\n", para.number_of_variables - para.num_types + 1);
  for (int t = 0; t < para.num_types; ++t) {
    for (int i = 0; i < stride - 1; ++i) {
      fprintf(fid_gnep, "%.9g\n", parameters[t * stride + i]);
    }
  }
  fprintf(fid_gnep, "0\n"); // Shared output bias.
  visit_descriptor_indices(para, [&](int i) { fprintf(fid_gnep, "%.9g\n", parameters[i]); });

  fprintf(fid_gnep, "@ q_scaler %d\n", para.dim);
  for (float scale : para.q_scaler_cpu) {
    fprintf(fid_gnep, "%.9g\n", scale);
  }
  if (para.flexible_zbl) {
    const int count = 5 * para.num_types * (para.num_types + 1);
    fprintf(fid_gnep, "@ zbl_parameters %d\n", count);
    for (int i = 0; i < count; ++i) {
      fprintf(fid_gnep, "%.9g\n", para.zbl_para[i]);
    }
  }
  if (fflush(fid_gnep) != 0 || ferror(fid_gnep)) {
    PRINT_INPUT_ERROR("Failed to write GNEP model (nep.txt or snapshot).");
  }
}

static void copy_predictions(Dataset& dataset)
{
  dataset.energy.copy_to_host(dataset.energy_cpu.data());
  dataset.virial.copy_to_host(dataset.virial_cpu.data());
  dataset.force.copy_to_host(dataset.force_cpu.data());
}

void Fitness::write_snapshot(Parameters& para, int epoch, float* parameters)
{
  time_t rawtime;
  time(&rawtime);
  struct tm* timeinfo = localtime(&rawtime);
  char buffer[200];
  strftime(buffer, sizeof(buffer), "nep_y%Y_m%m_d%d_h%H_m%M_s%S_epoch", timeinfo);
  std::string filename(buffer + std::to_string(epoch) + ".txt");

  FILE* fid_gnep = my_fopen(filename.c_str(), "w");
  write_gnep_txt(fid_gnep, para, parameters);
  if (fclose(fid_gnep) != 0) {
    PRINT_INPUT_ERROR("Failed to close GNEP model.");
  }
}

void Fitness::report_error(
  Parameters& para,
  float time_used,
  const int epoch,
  const float loss_total,
  const float rmse_energy_train,
  const float rmse_force_train,
  const float rmse_virial_train,
  const float lr,
  float* parameters)
{
  float rmse_energy_test = 0.0f;
  float rmse_force_test = 0.0f;
  float rmse_virial_test = 0.0f;
  if (has_test_set) {
    potential->find_force(
      para,
      parameters,
      false,
      test_set,
      false,
      true,
      0,
      1,
      test_set[0].Nc,
      test_set[0].N,
      test_set[0].sum_virial_Nc * 6);
    Dataset& test = test_set[0];
    test.collect_errors(para, false);
    float energy_sum = 0.0f;
    float force_sum = 0.0f;
    float virial_sum = 0.0f;
    for (int n = 0; n < test.Nc; ++n) {
      energy_sum += test.energy_error(n);
      force_sum += test.force_error(n);
      virial_sum += test.virial_error(n);
    }
    rmse_energy_test = sqrt(energy_sum / test.Nc);
    rmse_force_test = sqrt(force_sum / (3 * test.N));
    if (test.sum_virial_Nc) {
      rmse_virial_test = sqrt(virial_sum / (6 * test.sum_virial_Nc));
    }
  }

  FILE* fid_gnep = my_fopen("nep.txt", "w");
  write_gnep_txt(fid_gnep, para, parameters);
  if (fclose(fid_gnep) != 0) {
    PRINT_INPUT_ERROR("Failed to close GNEP model.");
  }

  if (epoch % 100 == 0) {
    write_snapshot(para, epoch, parameters);
  }

  printf(
    "%-8d%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-15.7f%-13.5f\n",
    epoch,
    loss_total,
    rmse_energy_train,
    rmse_force_train,
    rmse_virial_train,
    rmse_energy_test,
    rmse_force_test,
    rmse_virial_test,
    lr,
    time_used);
  fprintf(
    fid_loss_out,
    "%-8d%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-13.5f%-15.7f%-13.5f\n",
    epoch,
    loss_total,
    rmse_energy_train,
    rmse_force_train,
    rmse_virial_train,
    rmse_energy_test,
    rmse_force_test,
    rmse_virial_test,
    lr,
    time_used);
  if (fflush(stdout) != 0 || ferror(stdout)) {
    PRINT_INPUT_ERROR("Failed to write GNEP progress.");
  }
  if (fflush(fid_loss_out) != 0 || ferror(fid_loss_out)) {
    PRINT_INPUT_ERROR("Failed to write loss.out.");
  }
  if (has_test_set) {
    copy_predictions(test_set[0]);
  }
}

// Only the training thread may terminate the process while CUDA work is in flight.
const char* Fitness::write_predictions(bool training)
{
  const char* names[] = {
    training ? "force_train.out" : "force_test.out",
    training ? "energy_train.out" : "energy_test.out",
    training ? "virial_train.out" : "virial_test.out",
    training ? "stress_train.out" : "stress_test.out"};
  FILE* files[4] = {};
  const char* failed = nullptr;
  for (int i = 0; i < 4; ++i) {
    files[i] = fopen(names[i], "w");
    if (!files[i]) {
      failed = names[i];
      break;
    }
  }
  if (!failed && setvbuf(files[0], force_buffer_.data(), _IOFBF, force_buffer_.size()) != 0) {
    failed = names[0];
  }
  for (int i = 0; !failed && i < (training ? num_batches : 1); ++i) {
    Dataset& dataset = training ? train_set[i].prediction_set()[0] : test_set[0];
    if (!update_energy_force_virial(files[1], files[0], files[2], files[3], dataset)) {
      failed = names[0];
    }
  }
  for (int i : {1, 0, 2, 3}) {
    if (files[i]) {
      const bool error = ferror(files[i]);
      if ((fclose(files[i]) != 0 || error) && !failed) {
        failed = names[i];
      }
    }
  }
  return failed;
}

bool Fitness::update_energy_force_virial(
  FILE* fid_energy, FILE* fid_force, FILE* fid_virial, FILE* fid_stress, Dataset& dataset)
{
  // Reference forces and their order are fixed for the lifetime of the dataset.
  auto& text = dataset.force_reference_text;
  if (text.empty()) {
    text.resize(dataset.N);
    for (int n = 0; n < dataset.N; ++n) {
      const int length = snprintf(
        text[n].data(),
        text[n].size(),
        "%g %g %g\n",
        dataset.force_ref_cpu[n],
        dataset.force_ref_cpu[n + dataset.N],
        dataset.force_ref_cpu[n + dataset.N * 2]);
      if (length < 0 || static_cast<size_t>(length) >= text[n].size()) {
        return false;
      }
    }
  }
  for (int n = 0; n < dataset.N; ++n) {
    fprintf(
      fid_force,
      "%g %g %g %s",
      dataset.force_cpu[n],
      dataset.force_cpu[n + dataset.N],
      dataset.force_cpu[n + dataset.N * 2],
      text[n].data());
  }

  output(false, 1, fid_energy, dataset.energy_cpu.data(), dataset.energy_ref_cpu.data(), dataset);
  output(false, 6, fid_virial, dataset.virial_cpu.data(), dataset.virial_ref_cpu.data(), dataset);
  output(true, 6, fid_stress, dataset.virial_cpu.data(), dataset.virial_ref_cpu.data(), dataset);
  return true;
}

void Fitness::update_dipole(FILE* fid_dipole, Dataset& dataset)
{
  dataset.virial.copy_to_host(dataset.virial_cpu.data());
  output(false, 3, fid_dipole, dataset.virial_cpu.data(), dataset.virial_ref_cpu.data(), dataset);
}

void Fitness::update_polarizability(FILE* fid_polarizability, Dataset& dataset)
{
  dataset.virial.copy_to_host(dataset.virial_cpu.data());
  output(
    false,
    6,
    fid_polarizability,
    dataset.virial_cpu.data(),
    dataset.virial_ref_cpu.data(),
    dataset);
}

void Fitness::predict(Parameters& para, float* parameters)
{
  for (auto& batch : train_set) {
    // A single shard already has input order. Merge balanced shards once on device 0.
    if (!batch.output_structures.empty()) {
      batch.merged = std::vector<Dataset>(1);
      batch.merged[0].construct(
        para, batch.output_structures, false, 0, batch.num_configurations, 0);
      batch.output_structures.clear();
    } else {
      batch.prediction_set()[0].print_summary(para);
    }
    potential->find_force(
      para,
      parameters,
      false,
      batch.prediction_set(),
      false,
      false,
      0,
      1,
      batch.num_configurations,
      batch.num_atoms,
      batch.virial_components);
    copy_predictions(batch.prediction_set()[0]);
  }
}
