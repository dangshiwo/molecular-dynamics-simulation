/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Add a constant z-direction force to atoms of a selected species while their
current wrapped z coordinate lies in one or two z regions.
------------------------------------------------------------------------------*/

#include "add_z_region_force.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstring>
#include <string>

static __global__ void add_z_region_force(
  const int number_of_atoms,
  const int target_type,
  const int num_regions,
  const double z_min_0,
  const double z_max_0,
  const double fz_0,
  const double z_min_1,
  const double z_max_1,
  const double fz_1,
  const int pbc_z,
  const double Lz,
  const int* g_type,
  const double* g_z,
  double* g_fz)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= number_of_atoms || g_type[n] != target_type) {
    return;
  }

  double z = g_z[n];
  if (pbc_z == 1 && Lz > 0.0) {
    z -= floor(z / Lz) * Lz;
  }

  if (z >= z_min_0 && z < z_max_0) {
    g_fz[n] += fz_0;
  }
  if (num_regions == 2 && z >= z_min_1 && z < z_max_1) {
    g_fz[n] += fz_1;
  }
}

void Add_Z_Region_Force::compute(Atom& atom, const Box& box)
{
  const int number_of_atoms = atom.number_of_atoms;
  for (int call = 0; call < num_calls_; ++call) {
    add_z_region_force<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      target_type_[call],
      num_regions_[call],
      z_min_[call][0],
      z_max_[call][0],
      fz_[call][0],
      z_min_[call][1],
      z_max_[call][1],
      fz_[call][1],
      box.pbc_z,
      box.cpu_h[8],
      atom.type.data(),
      atom.position_per_atom.data() + number_of_atoms * 2,
      atom.force_per_atom.data() + number_of_atoms * 2);
    GPU_CHECK_KERNEL
  }
}

void Add_Z_Region_Force::parse(const char** param, int num_param, const Atom& atom, const Box& box)
{
  printf("Add z-region force.\n");

  if (num_param != 5 && num_param != 8) {
    PRINT_INPUT_ERROR(
      "add_z_region_force should be: element z_min z_max fz [z_min2 z_max2 fz2].\n");
  }

  if (!box.is_orthogonal) {
    PRINT_INPUT_ERROR("add_z_region_force currently requires an orthogonal box.\n");
  }

  std::string target_symbol(param[1]);
  int target_type = -1;
  int target_count = 0;
  for (int n = 0; n < atom.number_of_atoms; ++n) {
    if (atom.cpu_atom_symbol[n] == target_symbol) {
      target_type = atom.cpu_type[n];
      ++target_count;
    }
  }
  if (target_type < 0 || target_count == 0) {
    PRINT_INPUT_ERROR("Cannot find the requested element in model.xyz for add_z_region_force.\n");
  }

  target_type_[num_calls_] = target_type;
  num_regions_[num_calls_] = (num_param == 8) ? 2 : 1;

  for (int r = 0; r < num_regions_[num_calls_]; ++r) {
    const int base = 2 + r * 3;
    if (!is_valid_real(param[base], &z_min_[num_calls_][r])) {
      PRINT_INPUT_ERROR("z_min should be a number.\n");
    }
    if (!is_valid_real(param[base + 1], &z_max_[num_calls_][r])) {
      PRINT_INPUT_ERROR("z_max should be a number.\n");
    }
    if (!is_valid_real(param[base + 2], &fz_[num_calls_][r])) {
      PRINT_INPUT_ERROR("fz should be a number.\n");
    }
    if (z_min_[num_calls_][r] < 0.0 || z_max_[num_calls_][r] > box.cpu_h[8]) {
      PRINT_INPUT_ERROR("z-region should satisfy 0 <= z_min < z_max <= Lz.\n");
    }
    if (z_min_[num_calls_][r] >= z_max_[num_calls_][r]) {
      PRINT_INPUT_ERROR("z_min should be smaller than z_max.\n");
    }
  }

  for (int r = num_regions_[num_calls_]; r < 2; ++r) {
    z_min_[num_calls_][r] = 0.0;
    z_max_[num_calls_][r] = 0.0;
    fz_[num_calls_][r] = 0.0;
  }

  printf("    element = %s, type = %d, count = %d.\n", param[1], target_type, target_count);
  for (int r = 0; r < num_regions_[num_calls_]; ++r) {
    printf(
      "    region %d: %g <= z < %g A, fz = %g eV/A.\n",
      r + 1,
      z_min_[num_calls_][r],
      z_max_[num_calls_][r],
      fz_[num_calls_][r]);
  }

  ++num_calls_;
  if (num_calls_ > 10) {
    PRINT_INPUT_ERROR("add_z_region_force cannot be used more than 10 times in one run.\n");
  }
}

void Add_Z_Region_Force::finalize() { num_calls_ = 0; }
