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

#pragma once

class Atom;
class Box;

class Add_Z_Region_Force
{
public:
  void parse(const char** param, int num_param, const Atom& atom, const Box& box);
  void compute(Atom& atom, const Box& box);
  void finalize();

private:
  int num_calls_ = 0;
  int target_type_[10];
  int num_regions_[10];
  double z_min_[10][2];
  double z_max_[10][2];
  double fz_[10][2];
};
