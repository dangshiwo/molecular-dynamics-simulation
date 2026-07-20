% Channel-average velocity analysis for driven water flow.
%
% This script reads the GPUMD outputs in the current folder:
%   run.in
%   model.xyz
%   water_flow.xyz
%
% Slip length is computed from:
%   tau = tau0 * asinh(vs / v0)
%   lambda = tau / vs
%   ls = mu / lambda
%
% The average flow velocity is computed only for water atoms in
% 4.2 <= y <= 20.8 A.
%
% Units:
%   time: ps
%   distance: A, nm
%   velocity in trajectory: A/fs
%   velocity in friction calculation: m/s
%   stress: Pa
%   viscosity: Pa*s
%   friction coefficient lambda: Pa*s/m

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end

run_file = fullfile(script_dir, 'run.in');
model_file = fullfile(script_dir, 'model.xyz');
traj_file = fullfile(script_dir, 'water_flow.xyz');

if ~isfile(run_file)
    error('Cannot find run.in in %s.', script_dir);
end
if ~isfile(model_file)
    error('Cannot find model.xyz in %s.', script_dir);
end
if ~isfile(traj_file)
    error(['Cannot find water_flow.xyz. Run GPUMD in this folder first, ', ...
           'then run this MATLAB script.']);
end

% Analysis parameters.
bin_width_A = 1.0;
channel_y_min_A = 4.2;
channel_y_max_A = 20.8;
smooth_window_frames = 100;
steady_tail_fraction = 0.10;
steady_tolerance_fraction = 0.02;
steady_required_fraction = 0.95;
minimum_steady_fraction = 0.10;
fallback_discard_time_ps = 100.0;

% Friction-slip parameters for the unstrained reference state.
tau0_Pa = 0.688e6;
v0_m_per_s = 46.5;
mu_Pa_s = 0.000855;

run_info = read_run_info(run_file, 'water_flow.xyz');
lower_wall_y_A = channel_y_min_A;
upper_wall_y_A = channel_y_max_A;

raw = read_water_flow_xyz( ...
    traj_file, run_info, lower_wall_y_A, upper_wall_y_A, bin_width_A);

if raw.frames_read < 1
    error('No frames were read from water_flow.xyz.');
end
if isfinite(run_info.expected_frames) && raw.frames_read < run_info.expected_frames
    warning(['Only %d frames were found, but %d frames are expected from run.in. ', ...
             'The analysis uses the available frames.'], ...
            raw.frames_read, run_info.expected_frames);
end

detection = detect_steady_start( ...
    raw.time_ps, raw.vz_water_A_per_fs, smooth_window_frames, ...
    steady_tail_fraction, steady_tolerance_fraction, steady_required_fraction, ...
    minimum_steady_fraction, fallback_discard_time_ps, raw.frame_interval_ps);

result = compute_steady_results(raw, detection, tau0_Pa, v0_m_per_s, mu_Pa_s);

out_png = fullfile(script_dir, 'friction_slip_single.png');
out_mat = fullfile(script_dir, 'friction_slip_single.mat');
out_summary = fullfile(script_dir, 'friction_slip_single_summary.txt');

make_figure(out_png, raw, result, detection, lower_wall_y_A, upper_wall_y_A);
write_summary_file(out_summary, raw, result, detection, run_info, ...
    lower_wall_y_A, upper_wall_y_A);

time_ps = raw.time_ps;
vz_water_A_per_fs = raw.vz_water_A_per_fs;
vz_oxygen_A_per_fs = raw.vz_oxygen_A_per_fs;
temperature_K = raw.temperature_K;
y_center_A = raw.y_center_A;
vz_profile_water_A_per_fs = result.vz_profile_water_A_per_fs;
vz_profile_oxygen_A_per_fs = result.vz_profile_oxygen_A_per_fs;
avg_water_molecules_per_bin = result.avg_water_molecules_per_bin;
oxygen_count_z_region_by_frame = raw.oxygen_count_z_region_by_frame;
avg_oxygen_count_z_region_all = result.avg_oxygen_count_z_region_all;
avg_oxygen_count_z_region_steady = result.avg_oxygen_count_z_region_steady;
force_eV_per_A = run_info.force_eV_per_A;
frames_read = raw.frames_read;
frame_interval_ps = raw.frame_interval_ps;
discard_equil_frames = detection.discard_equil_frames;
discard_equil_time_ps = detection.discard_equil_time_ps;
steady_frames = result.steady_frames;
steady_time_ps = result.steady_time_ps;
v_ref_m_per_s = detection.v_ref_m_per_s;
steady_band_low_m_per_s = detection.band_low_m_per_s;
steady_band_high_m_per_s = detection.band_high_m_per_s;
steady_band_fraction = detection.band_fraction_after_start;
vs_A_per_fs = result.vs_A_per_fs;
vs_m_per_s = result.vs_m_per_s;
tau_Pa = result.tau_Pa;
tau_MPa = result.tau_MPa;
lambda_Pa_s_per_m = result.lambda_Pa_s_per_m;
slip_length_m = result.slip_length_m;
slip_length_nm = result.slip_length_nm;
slip_length_A = result.slip_length_A;
average_temperature_K = result.average_temperature_K;

save(out_mat, ...
    'time_ps', 'vz_water_A_per_fs', 'vz_oxygen_A_per_fs', 'temperature_K', ...
    'y_center_A', 'vz_profile_water_A_per_fs', 'vz_profile_oxygen_A_per_fs', ...
    'avg_water_molecules_per_bin', 'oxygen_count_z_region_by_frame', ...
    'avg_oxygen_count_z_region_all', 'avg_oxygen_count_z_region_steady', ...
    'force_eV_per_A', 'frames_read', 'frame_interval_ps', ...
    'discard_equil_frames', 'discard_equil_time_ps', ...
    'steady_frames', 'steady_time_ps', 'v_ref_m_per_s', ...
    'steady_band_low_m_per_s', 'steady_band_high_m_per_s', ...
    'steady_band_fraction', 'vs_A_per_fs', 'vs_m_per_s', 'tau_Pa', ...
    'tau_MPa', 'lambda_Pa_s_per_m', 'mu_Pa_s', 'slip_length_m', ...
    'slip_length_nm', 'slip_length_A', 'average_temperature_K', ...
    'lower_wall_y_A', 'upper_wall_y_A', 'tau0_Pa', 'v0_m_per_s', ...
    'run_info', 'raw', 'detection', 'result');

fprintf('Actual total frames read:       %d\n', raw.frames_read);
fprintf('Frame interval:                 %.8g ps\n', raw.frame_interval_ps);
fprintf('Force:                          %.8g eV/A\n', run_info.force_eV_per_A);
fprintf('Avg O in %.8g <= z < %.8g A:    %.8g (all), %.8g (steady)\n', ...
    run_info.force_region_min_A, run_info.force_region_max_A, ...
    result.avg_oxygen_count_z_region_all, result.avg_oxygen_count_z_region_steady);
fprintf('Auto discarded frames:          %d (%.8g ps)\n', ...
    detection.discard_equil_frames, detection.discard_equil_time_ps);
fprintf('Effective steady-state frames:  %d (%.8g ps)\n', ...
    result.steady_frames, result.steady_time_ps);
fprintf('Channel y range:                %.8g A to %.8g A\n', ...
    lower_wall_y_A, upper_wall_y_A);
fprintf('Steady average flow vs:         %.8g m/s\n', result.vs_m_per_s);
fprintf('tau:                            %.8g MPa\n', result.tau_MPa);
fprintf('lambda:                         %.8g Pa*s/m\n', result.lambda_Pa_s_per_m);
fprintf('Slip length:                    %.8g nm\n', result.slip_length_nm);
fprintf('Saved figure:                   %s\n', out_png);
fprintf('Saved data:                     %s\n', out_mat);
fprintf('Saved summary:                  %s\n', out_summary);

function run_info = read_run_info(run_file, target_dump_file)
    run_info.time_step_fs = NaN;
    run_info.dump_interval_steps = NaN;
    run_info.production_run_steps = NaN;
    run_info.expected_frames = NaN;
    run_info.force_element = '';
    run_info.force_region_min_A = NaN;
    run_info.force_region_max_A = NaN;
    run_info.force_eV_per_A = NaN;

    fid = fopen(run_file, 'r');
    if fid < 0
        error('Cannot open %s.', run_file);
    end
    cleanup = onCleanup(@() fclose(fid));

    seen_target_dump = false;
    last_run_steps = NaN;
    while true
        line = fgetl(fid);
        if ~ischar(line)
            break;
        end
        line = strip_inline_comment(line);
        if isempty(line)
            continue;
        end

        parts = regexp(line, '\s+', 'split');
        keyword = lower(parts{1});

        if strcmp(keyword, 'time_step') && numel(parts) >= 2
            run_info.time_step_fs = str2double(parts{2});
        elseif strcmp(keyword, 'add_z_region_force') && numel(parts) >= 5
            run_info.force_element = parts{2};
            run_info.force_region_min_A = str2double(parts{3});
            run_info.force_region_max_A = str2double(parts{4});
            run_info.force_eV_per_A = str2double(parts{5});
        elseif strcmp(keyword, 'dump_xyz') && numel(parts) >= 5
            if strcmpi(parts{5}, target_dump_file)
                run_info.dump_interval_steps = str2double(parts{4});
                seen_target_dump = true;
            end
        elseif strcmp(keyword, 'run') && numel(parts) >= 2
            last_run_steps = str2double(parts{2});
            if seen_target_dump && isnan(run_info.production_run_steps)
                run_info.production_run_steps = last_run_steps;
            end
        end
    end

    if isnan(run_info.production_run_steps)
        run_info.production_run_steps = last_run_steps;
    end
    if isfinite(run_info.production_run_steps) && ...
            isfinite(run_info.dump_interval_steps) && run_info.dump_interval_steps > 0
        run_info.expected_frames = floor(run_info.production_run_steps / ...
            run_info.dump_interval_steps);
    end

    clear cleanup;
end

function line = strip_inline_comment(line)
    idx = strfind(line, '#');
    if ~isempty(idx)
        line = line(1:idx(1) - 1);
    end
    line = strtrim(line);
end

function [lower_y, upper_y] = read_wall_positions_y(model_file)
    fid = fopen(model_file, 'r');
    if fid < 0
        error('Cannot open %s.', model_file);
    end
    cleanup = onCleanup(@() fclose(fid));

    first_line = fgetl(fid);
    header_line = fgetl(fid); %#ok<NASGU>
    n_atoms = str2double(strtrim(first_line));
    if isnan(n_atoms) || n_atoms <= 0
        error('Bad atom-count line in %s.', model_file);
    end

    carbon_y = nan(n_atoms, 1);
    carbon_count = 0;
    for i = 1:n_atoms
        atom_line = fgetl(fid);
        if ~ischar(atom_line)
            break;
        end
        parts = regexp(strtrim(atom_line), '\s+', 'split');
        if numel(parts) >= 4 && strcmp(parts{1}, 'C')
            carbon_count = carbon_count + 1;
            carbon_y(carbon_count) = str2double(parts{3});
        end
    end

    if carbon_count < 1
        error('No carbon atoms were found in %s.', model_file);
    end
    carbon_y = carbon_y(1:carbon_count);
    lower_y = min(carbon_y);
    upper_y = max(carbon_y);

    clear cleanup;
end

function raw = read_water_flow_xyz(traj_file, run_info, lower_wall_y_A, ...
        upper_wall_y_A, bin_width_A)

    edges = lower_wall_y_A:bin_width_A:upper_wall_y_A;
    if edges(end) < upper_wall_y_A
        edges(end + 1) = upper_wall_y_A;
    end
    y_center_A = 0.5 * (edges(1:end-1) + edges(2:end));
    num_bins = numel(y_center_A);

    if isfinite(run_info.expected_frames) && run_info.expected_frames > 0
        alloc_frames = run_info.expected_frames;
    else
        alloc_frames = 1000;
    end

    vz_water_A_per_fs = nan(alloc_frames, 1);
    vz_oxygen_A_per_fs = nan(alloc_frames, 1);
    oxygen_count_z_region_by_frame = nan(alloc_frames, 1);
    temperature_K = nan(alloc_frames, 1);
    header_time_ps = nan(alloc_frames, 1);

    bin_water_mass_by_frame = zeros(alloc_frames, num_bins);
    bin_water_mvz_by_frame = zeros(alloc_frames, num_bins);
    bin_oxygen_count_by_frame = zeros(alloc_frames, num_bins);
    bin_oxygen_vz_sum_by_frame = zeros(alloc_frames, num_bins);

    amu_A2_fs2_to_eV = 103.6426965268;
    kB_eV_per_K = 8.617333262145e-5;
    mass_H = 1.0080000000;
    mass_O = 15.9990000000;
    z_region_min_A = run_info.force_region_min_A;
    z_region_max_A = run_info.force_region_max_A;
    if ~isfinite(z_region_min_A)
        z_region_min_A = 0.0;
    end
    if ~isfinite(z_region_max_A)
        z_region_max_A = 10.0;
    end

    fallback_interval_fs = NaN;
    if isfinite(run_info.time_step_fs) && isfinite(run_info.dump_interval_steps)
        fallback_interval_fs = run_info.time_step_fs * run_info.dump_interval_steps;
    end

    fid = fopen(traj_file, 'r');
    if fid < 0
        error('Cannot open %s.', traj_file);
    end
    cleanup = onCleanup(@() fclose(fid));

    frames_read = 0;
    while true
        line = fgetl(fid);
        if ~ischar(line)
            break;
        end
        line = strtrim(line);
        if isempty(line)
            continue;
        end

        n_atoms = str2double(line);
        if isnan(n_atoms) || n_atoms <= 0
            error('Bad atom-count line in %s: %s', traj_file, line);
        end

        header = fgetl(fid);
        if ~ischar(header)
            error('Unexpected end of file after atom count.');
        end

        frames_read = frames_read + 1;
        if frames_read > numel(vz_water_A_per_fs)
            grow_by = max(alloc_frames, 1000);
            new_size = numel(vz_water_A_per_fs) + grow_by;
            vz_water_A_per_fs(new_size, 1) = NaN; %#ok<AGROW>
            vz_oxygen_A_per_fs(new_size, 1) = NaN; %#ok<AGROW>
            oxygen_count_z_region_by_frame(new_size, 1) = NaN; %#ok<AGROW>
            temperature_K(new_size, 1) = NaN; %#ok<AGROW>
            header_time_ps(new_size, 1) = NaN; %#ok<AGROW>
            bin_water_mass_by_frame(new_size, num_bins) = 0; %#ok<AGROW>
            bin_water_mvz_by_frame(new_size, num_bins) = 0; %#ok<AGROW>
            bin_oxygen_count_by_frame(new_size, num_bins) = 0; %#ok<AGROW>
            bin_oxygen_vz_sum_by_frame(new_size, num_bins) = 0; %#ok<AGROW>
        end

        data = textscan(fid, '%s %f %f %f %f %f %f', n_atoms, ...
            'Delimiter', ' ', 'MultipleDelimsAsOne', true, 'ReturnOnError', false);
        if numel(data{1}) ~= n_atoms
            error('Unexpected end of file while reading frame %d.', frames_read);
        end

        species = data{1};
        y = data{3};
        z = data{4};
        vx = data{5};
        vy = data{6};
        vz = data{7};

        isO = strcmp(species, 'O');
        isH = strcmp(species, 'H');
        isWater = isO | isH;
        in_channel = y >= lower_wall_y_A & y <= upper_wall_y_A;
        isChannelWater = isWater & in_channel;
        isChannelO = isO & in_channel;

        mass = zeros(n_atoms, 1);
        mass(isO) = mass_O;
        mass(isH) = mass_H;

        water_mass_sum = sum(mass(isChannelWater));
        if water_mass_sum > 0
            vz_water_A_per_fs(frames_read) = ...
                sum(mass(isChannelWater) .* vz(isChannelWater)) / water_mass_sum;

            vcm_x = sum(mass(isChannelWater) .* vx(isChannelWater)) / water_mass_sum;
            vcm_y = sum(mass(isChannelWater) .* vy(isChannelWater)) / water_mass_sum;
            vcm_z = sum(mass(isChannelWater) .* vz(isChannelWater)) / water_mass_sum;
            thermal_v2 = (vx(isChannelWater) - vcm_x).^2 + ...
                         (vy(isChannelWater) - vcm_y).^2 + ...
                         (vz(isChannelWater) - vcm_z).^2;
            kinetic_eV = 0.5 * amu_A2_fs2_to_eV * ...
                sum(mass(isChannelWater) .* thermal_v2);
            dof = 3 * nnz(isChannelWater) - 3;
            if dof > 0
                temperature_K(frames_read) = 2.0 * kinetic_eV / (dof * kB_eV_per_K);
            end
        end

        if any(isChannelO)
            vz_oxygen_A_per_fs(frames_read) = mean(vz(isChannelO));
        end

        header_time_ps(frames_read) = read_header_time_ps(header);
        lz_A = read_header_lz_A(header);
        oxygen_z = z(isO);
        if isfinite(lz_A) && lz_A > 0.0
            oxygen_z = oxygen_z - floor(oxygen_z / lz_A) * lz_A;
        end
        oxygen_count_z_region_by_frame(frames_read) = ...
            sum(oxygen_z >= z_region_min_A & oxygen_z < z_region_max_A);

        water_y = y(isWater);
        water_vz = vz(isWater);
        water_mass = mass(isWater);
        [water_bin_id, water_valid] = assign_bins( ...
            water_y, lower_wall_y_A, upper_wall_y_A, bin_width_A, num_bins);
        water_bin_id = water_bin_id(water_valid);
        if ~isempty(water_bin_id)
            water_mass_valid = water_mass(water_valid);
            water_vz_valid = water_vz(water_valid);
            bin_water_mass_by_frame(frames_read, :) = ...
                accumarray(water_bin_id, water_mass_valid, [num_bins, 1], @sum, 0).';
            bin_water_mvz_by_frame(frames_read, :) = ...
                accumarray(water_bin_id, water_mass_valid .* water_vz_valid, ...
                           [num_bins, 1], @sum, 0).';
        end

        oxygen_y = y(isO);
        oxygen_vz = vz(isO);
        [oxygen_bin_id, oxygen_valid] = assign_bins( ...
            oxygen_y, lower_wall_y_A, upper_wall_y_A, bin_width_A, num_bins);
        oxygen_bin_id = oxygen_bin_id(oxygen_valid);
        if ~isempty(oxygen_bin_id)
            oxygen_vz_valid = oxygen_vz(oxygen_valid);
            bin_oxygen_count_by_frame(frames_read, :) = ...
                accumarray(oxygen_bin_id, ones(numel(oxygen_bin_id), 1), ...
                           [num_bins, 1], @sum, 0).';
            bin_oxygen_vz_sum_by_frame(frames_read, :) = ...
                accumarray(oxygen_bin_id, oxygen_vz_valid, [num_bins, 1], @sum, 0).';
        end
    end

    clear cleanup;

    vz_water_A_per_fs = vz_water_A_per_fs(1:frames_read);
    vz_oxygen_A_per_fs = vz_oxygen_A_per_fs(1:frames_read);
    oxygen_count_z_region_by_frame = oxygen_count_z_region_by_frame(1:frames_read);
    temperature_K = temperature_K(1:frames_read);
    header_time_ps = header_time_ps(1:frames_read);
    bin_water_mass_by_frame = bin_water_mass_by_frame(1:frames_read, :);
    bin_water_mvz_by_frame = bin_water_mvz_by_frame(1:frames_read, :);
    bin_oxygen_count_by_frame = bin_oxygen_count_by_frame(1:frames_read, :);
    bin_oxygen_vz_sum_by_frame = bin_oxygen_vz_sum_by_frame(1:frames_read, :);

    if nnz(isfinite(header_time_ps)) >= 2
        frame_interval_ps = median(diff(header_time_ps(isfinite(header_time_ps))));
    elseif isfinite(fallback_interval_fs)
        frame_interval_ps = fallback_interval_fs * 1.0e-3;
    else
        frame_interval_ps = NaN;
    end

    if isfinite(frame_interval_ps)
        time_ps = (1:frames_read).' * frame_interval_ps;
    elseif nnz(isfinite(header_time_ps)) == frames_read
        time_ps = header_time_ps - header_time_ps(1);
    else
        time_ps = (1:frames_read).';
    end

    raw.time_ps = time_ps;
    raw.header_time_ps = header_time_ps;
    raw.vz_water_A_per_fs = vz_water_A_per_fs;
    raw.vz_oxygen_A_per_fs = vz_oxygen_A_per_fs;
    raw.oxygen_count_z_region_by_frame = oxygen_count_z_region_by_frame;
    raw.avg_oxygen_count_z_region_all = mean_valid(oxygen_count_z_region_by_frame);
    raw.z_region_min_A = z_region_min_A;
    raw.z_region_max_A = z_region_max_A;
    raw.temperature_K = temperature_K;
    raw.y_center_A = y_center_A(:);
    raw.bin_width_A = bin_width_A;
    raw.bin_water_mass_by_frame = bin_water_mass_by_frame;
    raw.bin_water_mvz_by_frame = bin_water_mvz_by_frame;
    raw.bin_oxygen_count_by_frame = bin_oxygen_count_by_frame;
    raw.bin_oxygen_vz_sum_by_frame = bin_oxygen_vz_sum_by_frame;
    raw.frames_read = frames_read;
    raw.frame_interval_ps = frame_interval_ps;
    raw.frame_interval_fs = frame_interval_ps * 1.0e3;
end

function t_ps = read_header_time_ps(header)
    t_ps = NaN;
    tokens = regexp(header, 'Time=([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)', ...
        'tokens', 'once');
    if ~isempty(tokens)
        t_ps = str2double(tokens{1}) * 1.0e-3;
    end
end

function lz_A = read_header_lz_A(header)
    lz_A = NaN;
    tokens = regexp(header, 'Lattice="([^"]+)"', 'tokens', 'once');
    if isempty(tokens)
        return;
    end

    values = sscanf(tokens{1}, '%f');
    if numel(values) >= 9
        lz_A = values(9);
    end
end

function [bin_id, valid] = assign_bins(y, y_min_A, y_max_A, bin_width_A, num_bins)
    valid = y >= y_min_A & y <= y_max_A;
    bin_id = floor((y - y_min_A) / bin_width_A) + 1;
    bin_id(bin_id < 1) = 1;
    bin_id(bin_id > num_bins) = num_bins;
    bin_id = bin_id(:);
    valid = valid(:);
end

function detection = detect_steady_start(time_ps, vz_A_per_fs, smooth_window_frames, ...
        tail_fraction, tolerance_fraction, required_fraction, minimum_steady_fraction, ...
        fallback_discard_time_ps, frame_interval_ps)

    n_frames = numel(vz_A_per_fs);
    smooth_window_used = max(1, min(smooth_window_frames, n_frames));
    vz_smooth_A_per_fs = movmean(vz_A_per_fs, smooth_window_used, 'omitnan');
    vz_smooth_m_per_s = vz_smooth_A_per_fs * 1.0e5;

    tail_frames = max(1, round(tail_fraction * n_frames));
    tail_start = max(1, n_frames - tail_frames + 1);
    v_ref_m_per_s = mean_valid(vz_smooth_m_per_s(tail_start:end));

    band_low_m_per_s = NaN;
    band_high_m_per_s = NaN;
    steady_start_frame = NaN;
    band_fraction_after_start = NaN;
    steady_detection_failed = true;

    if isfinite(v_ref_m_per_s) && abs(v_ref_m_per_s) > eps
        band_a = v_ref_m_per_s * (1.0 - tolerance_fraction);
        band_b = v_ref_m_per_s * (1.0 + tolerance_fraction);
        band_low_m_per_s = min(band_a, band_b);
        band_high_m_per_s = max(band_a, band_b);

        in_band = isfinite(vz_smooth_m_per_s) & ...
            vz_smooth_m_per_s >= band_low_m_per_s & ...
            vz_smooth_m_per_s <= band_high_m_per_s;

        min_steady_frames = max(10, round(minimum_steady_fraction * n_frames));
        last_candidate = max(1, n_frames - min_steady_frames + 1);
        for i = 1:last_candidate
            fraction = sum(in_band(i:end)) / numel(in_band(i:end));
            if fraction >= required_fraction
                steady_start_frame = i;
                band_fraction_after_start = fraction;
                steady_detection_failed = false;
                break;
            end
        end
    end

    if steady_detection_failed
        if isfinite(frame_interval_ps) && frame_interval_ps > 0
            fallback_discard_frames = round(fallback_discard_time_ps / frame_interval_ps);
        else
            fallback_discard_frames = 0;
        end
        fallback_discard_frames = min(max(fallback_discard_frames, 0), max(n_frames - 1, 0));
        discard_equil_frames = fallback_discard_frames;
        steady_start_frame = discard_equil_frames + 1;
        if isfinite(band_low_m_per_s)
            in_band = isfinite(vz_smooth_m_per_s) & ...
                vz_smooth_m_per_s >= band_low_m_per_s & ...
                vz_smooth_m_per_s <= band_high_m_per_s;
            band_fraction_after_start = sum(in_band(steady_start_frame:end)) / ...
                numel(in_band(steady_start_frame:end));
        end
    else
        discard_equil_frames = steady_start_frame - 1;
    end

    if discard_equil_frames > 0 && discard_equil_frames <= numel(time_ps)
        discard_equil_time_ps = time_ps(discard_equil_frames);
    else
        discard_equil_time_ps = 0.0;
    end

    detection.vz_smooth_A_per_fs = vz_smooth_A_per_fs;
    detection.vz_smooth_m_per_s = vz_smooth_m_per_s;
    detection.smooth_window_used = smooth_window_used;
    detection.tail_fraction = tail_fraction;
    detection.tail_frames = tail_frames;
    detection.tail_start_frame = tail_start;
    detection.tolerance_fraction = tolerance_fraction;
    detection.required_fraction = required_fraction;
    detection.minimum_steady_fraction = minimum_steady_fraction;
    detection.v_ref_m_per_s = v_ref_m_per_s;
    detection.band_low_m_per_s = band_low_m_per_s;
    detection.band_high_m_per_s = band_high_m_per_s;
    detection.steady_start_frame = steady_start_frame;
    detection.discard_equil_frames = discard_equil_frames;
    detection.discard_equil_time_ps = discard_equil_time_ps;
    detection.band_fraction_after_start = band_fraction_after_start;
    detection.steady_detection_failed = steady_detection_failed;
    detection.fallback_discard_time_ps = fallback_discard_time_ps;
end

function result = compute_steady_results(raw, detection, tau0_Pa, v0_m_per_s, mu_Pa_s)
    steady_start = min(max(detection.discard_equil_frames + 1, 1), raw.frames_read);
    steady_idx = steady_start:raw.frames_read;
    steady_frames = numel(steady_idx);

    bin_water_mass_sum = sum(raw.bin_water_mass_by_frame(steady_idx, :), 1);
    bin_water_mvz_sum = sum(raw.bin_water_mvz_by_frame(steady_idx, :), 1);
    bin_oxygen_count_sum = sum(raw.bin_oxygen_count_by_frame(steady_idx, :), 1);
    bin_oxygen_vz_sum = sum(raw.bin_oxygen_vz_sum_by_frame(steady_idx, :), 1);

    vz_profile_water_A_per_fs = nan(1, numel(raw.y_center_A));
    has_water_mass = bin_water_mass_sum > 0;
    vz_profile_water_A_per_fs(has_water_mass) = ...
        bin_water_mvz_sum(has_water_mass) ./ bin_water_mass_sum(has_water_mass);

    vz_profile_oxygen_A_per_fs = nan(1, numel(raw.y_center_A));
    has_oxygen = bin_oxygen_count_sum > 0;
    vz_profile_oxygen_A_per_fs(has_oxygen) = ...
        bin_oxygen_vz_sum(has_oxygen) ./ bin_oxygen_count_sum(has_oxygen);

    avg_water_molecules_per_bin = bin_oxygen_count_sum / steady_frames;
    vs_A_per_fs = mean_valid(raw.vz_water_A_per_fs(steady_idx));
    vs_oxygen_A_per_fs = mean_valid(raw.vz_oxygen_A_per_fs(steady_idx));
    vs_m_per_s = vs_A_per_fs * 1.0e5;
    vs_oxygen_m_per_s = vs_oxygen_A_per_fs * 1.0e5;

    if isfinite(vs_m_per_s) && abs(vs_m_per_s) > eps
        tau_Pa = tau0_Pa * asinh(vs_m_per_s / v0_m_per_s);
        lambda_Pa_s_per_m = tau_Pa / vs_m_per_s;
        slip_length_m = mu_Pa_s / lambda_Pa_s_per_m;
    else
        tau_Pa = NaN;
        lambda_Pa_s_per_m = NaN;
        slip_length_m = NaN;
    end

    result.steady_start_frame = steady_start;
    result.steady_frames = steady_frames;
    result.steady_time_ps = steady_frames * raw.frame_interval_ps;
    result.average_temperature_K = mean_valid(raw.temperature_K(steady_idx));
    result.avg_oxygen_count_z_region_all = mean_valid(raw.oxygen_count_z_region_by_frame);
    result.avg_oxygen_count_z_region_steady = ...
        mean_valid(raw.oxygen_count_z_region_by_frame(steady_idx));
    result.vz_profile_water_A_per_fs = vz_profile_water_A_per_fs(:);
    result.vz_profile_oxygen_A_per_fs = vz_profile_oxygen_A_per_fs(:);
    result.avg_water_molecules_per_bin = avg_water_molecules_per_bin(:);
    result.vs_A_per_fs = vs_A_per_fs;
    result.vs_m_per_s = vs_m_per_s;
    result.vs_oxygen_A_per_fs = vs_oxygen_A_per_fs;
    result.vs_oxygen_m_per_s = vs_oxygen_m_per_s;
    result.tau0_Pa = tau0_Pa;
    result.v0_m_per_s = v0_m_per_s;
    result.mu_Pa_s = mu_Pa_s;
    result.tau_Pa = tau_Pa;
    result.tau_MPa = tau_Pa * 1.0e-6;
    result.lambda_Pa_s_per_m = lambda_Pa_s_per_m;
    result.slip_length_m = slip_length_m;
    result.slip_length_nm = slip_length_m * 1.0e9;
    result.slip_length_A = slip_length_m * 1.0e10;
end

function value = mean_valid(values)
    values = values(isfinite(values));
    if isempty(values)
        value = NaN;
    else
        value = mean(values);
    end
end

function make_figure(out_png, raw, result, detection, lower_wall_y_A, upper_wall_y_A)
    fig = figure('Color', 'w', 'Name', 'Channel velocity analysis');
    tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

    nexttile;
    time_ps = raw.time_ps;
    vz_water_m_per_s = raw.vz_water_A_per_fs * 1.0e5;
    hold on;
    if isfinite(detection.band_low_m_per_s) && isfinite(detection.band_high_m_per_s)
        fill([time_ps(1), time_ps(end), time_ps(end), time_ps(1)], ...
             [detection.band_low_m_per_s, detection.band_low_m_per_s, ...
              detection.band_high_m_per_s, detection.band_high_m_per_s], ...
             [0.92 0.92 0.92], 'EdgeColor', 'none', 'DisplayName', '2% band');
    end
    plot(time_ps, vz_water_m_per_s, '-', 'Color', [0.68 0.78 0.95], ...
        'LineWidth', 0.7, 'DisplayName', 'raw <v_z>');
    plot(time_ps, detection.vz_smooth_m_per_s, 'b-', 'LineWidth', 1.5, ...
        'DisplayName', 'smoothed <v_z>');
    if isfinite(detection.v_ref_m_per_s)
        plot([time_ps(1), time_ps(end)], [detection.v_ref_m_per_s, detection.v_ref_m_per_s], ...
            'r--', 'LineWidth', 1.1, 'DisplayName', 'last 10% mean');
    end
    steady_start_time = raw.time_ps(result.steady_start_frame);
    yl = ylim;
    plot([steady_start_time, steady_start_time], yl, 'k--', 'LineWidth', 1.0, ...
        'DisplayName', 'steady start');
    ylim(yl);
    hold off;
    grid on;
    xlabel('production time (ps)');
    ylabel('<v_z> in channel (m/s)');
    title(sprintf('Channel average velocity, %.3g <= y <= %.3g A, steady start frame %d', ...
        lower_wall_y_A, upper_wall_y_A, result.steady_start_frame));
    legend('show', 'Location', 'best');
    if numel(time_ps) > 1
        xlim([time_ps(1), time_ps(end)]);
    end

    nexttile;
    plot(raw.y_center_A, result.vz_profile_water_A_per_fs * 1.0e5, '-o', ...
        'LineWidth', 1.4, 'MarkerSize', 3, 'DisplayName', 'water mass-weighted');
    hold on;
    plot(raw.y_center_A, result.vz_profile_oxygen_A_per_fs * 1.0e5, '-s', ...
        'LineWidth', 1.0, 'MarkerSize', 3, 'DisplayName', 'oxygen check');
    yl = ylim;
    plot([lower_wall_y_A, lower_wall_y_A], yl, 'k--', 'LineWidth', 0.8, ...
        'DisplayName', 'channel min');
    plot([upper_wall_y_A, upper_wall_y_A], yl, 'k-.', 'LineWidth', 0.8, ...
        'DisplayName', 'channel max');
    ylim(yl);
    hold off;
    grid on;
    xlabel('y (A)');
    ylabel('steady v_z(y) (m/s)');
    title(sprintf('Steady velocity profile, %.3g <= y <= %.3g A', ...
        lower_wall_y_A, upper_wall_y_A));
    legend('show', 'Location', 'best');
    xlim([lower_wall_y_A, upper_wall_y_A]);

    saveas(fig, out_png);
end

function write_summary_file(out_summary, raw, result, detection, run_info, ...
        lower_wall_y_A, upper_wall_y_A)

    fid = fopen(out_summary, 'w');
    if fid < 0
        error('Cannot write %s.', out_summary);
    end
    cleanup = onCleanup(@() fclose(fid));

    fprintf(fid, 'Friction-coefficient slip analysis\n');
    fprintf(fid, '==================================\n\n');
    fprintf(fid, 'Slip definition: ls = mu / lambda, lambda = tau / vs\n');
    fprintf(fid, 'Stress model: tau = tau0 * asinh(vs / v0)\n');
    fprintf(fid, 'vz(y) is only used as a plug-flow diagnostic.\n\n');

    fprintf(fid, 'actual_total_frames_read = %d\n', raw.frames_read);
    fprintf(fid, 'expected_frames_from_run_in = %.12g\n', run_info.expected_frames);
    fprintf(fid, 'frame_interval_fs = %.12g\n', raw.frame_interval_fs);
    fprintf(fid, 'frame_interval_ps = %.12g\n', raw.frame_interval_ps);
    fprintf(fid, 'production_time_ps_from_frames = %.12g\n', raw.frames_read * raw.frame_interval_ps);
    fprintf(fid, 'force_element = %s\n', run_info.force_element);
    fprintf(fid, 'force_region_min_A = %.12g\n', run_info.force_region_min_A);
    fprintf(fid, 'force_region_max_A = %.12g\n', run_info.force_region_max_A);
    fprintf(fid, 'force_eV_per_A = %.12g\n', run_info.force_eV_per_A);
    fprintf(fid, 'avg_oxygen_count_z_region_all_frames = %.12g\n', ...
        result.avg_oxygen_count_z_region_all);
    fprintf(fid, 'avg_oxygen_count_z_region_steady_frames = %.12g\n', ...
        result.avg_oxygen_count_z_region_steady);
    fprintf(fid, 'lower_wall_y_A = %.12g\n', lower_wall_y_A);
    fprintf(fid, 'upper_wall_y_A = %.12g\n\n', upper_wall_y_A);

    fprintf(fid, 'Steady-state detection from <vz>(t):\n');
    fprintf(fid, 'smooth_window_frames = %d\n', detection.smooth_window_used);
    fprintf(fid, 'steady_tail_fraction = %.12g\n', detection.tail_fraction);
    fprintf(fid, 'steady_tail_frames = %d\n', detection.tail_frames);
    fprintf(fid, 'steady_tolerance_fraction = %.12g\n', detection.tolerance_fraction);
    fprintf(fid, 'steady_required_fraction = %.12g\n', detection.required_fraction);
    fprintf(fid, 'minimum_steady_fraction = %.12g\n', detection.minimum_steady_fraction);
    fprintf(fid, 'steady_detection_failed = %d\n', detection.steady_detection_failed);
    fprintf(fid, 'v_ref_m_per_s = %.12g\n', detection.v_ref_m_per_s);
    fprintf(fid, 'steady_band_low_m_per_s = %.12g\n', detection.band_low_m_per_s);
    fprintf(fid, 'steady_band_high_m_per_s = %.12g\n', detection.band_high_m_per_s);
    fprintf(fid, 'band_fraction_after_start = %.12g\n', detection.band_fraction_after_start);
    fprintf(fid, 'steady_start_frame = %d\n', detection.steady_start_frame);
    fprintf(fid, 'discarded_equilibration_frames = %d\n', detection.discard_equil_frames);
    fprintf(fid, 'discarded_equilibration_time_ps = %.12g\n', detection.discard_equil_time_ps);
    fprintf(fid, 'effective_steady_state_frames = %d\n', result.steady_frames);
    fprintf(fid, 'effective_steady_state_time_ps = %.12g\n\n', result.steady_time_ps);

    fprintf(fid, 'Friction-slip result:\n');
    fprintf(fid, 'target_tau0_Pa = %.12g\n', result.tau0_Pa);
    fprintf(fid, 'target_tau0_MPa = %.12g\n', result.tau0_Pa * 1.0e-6);
    fprintf(fid, 'target_v0_m_per_s = %.12g\n', result.v0_m_per_s);
    fprintf(fid, 'mu_Pa_s = %.12g\n', result.mu_Pa_s);
    fprintf(fid, 'mu_mPa_s = %.12g\n', result.mu_Pa_s * 1.0e3);
    fprintf(fid, 'vs_A_per_fs = %.12g\n', result.vs_A_per_fs);
    fprintf(fid, 'vs_m_per_s = %.12g\n', result.vs_m_per_s);
    fprintf(fid, 'vs_oxygen_check_A_per_fs = %.12g\n', result.vs_oxygen_A_per_fs);
    fprintf(fid, 'vs_oxygen_check_m_per_s = %.12g\n', result.vs_oxygen_m_per_s);
    fprintf(fid, 'tau_Pa = %.12g\n', result.tau_Pa);
    fprintf(fid, 'tau_MPa = %.12g\n', result.tau_MPa);
    fprintf(fid, 'lambda_Pa_s_per_m = %.12g\n', result.lambda_Pa_s_per_m);
    fprintf(fid, 'slip_length_m = %.12g\n', result.slip_length_m);
    fprintf(fid, 'slip_length_nm = %.12g\n', result.slip_length_nm);
    fprintf(fid, 'slip_length_A = %.12g\n', result.slip_length_A);
    fprintf(fid, 'average_temperature_K = %.12g\n\n', result.average_temperature_K);

    fprintf(fid, 'Average water molecules per bin:\n');
    fprintf(fid, 'bin_index y_center_A avg_water_molecules\n');
    for i = 1:numel(raw.y_center_A)
        fprintf(fid, '%d %.12g %.12g\n', i, raw.y_center_A(i), ...
            result.avg_water_molecules_per_bin(i));
    end

    fprintf(fid, '\nSteady velocity profile for plug-flow diagnosis:\n');
    fprintf(fid, 'bin_index y_center_A vz_water_m_per_s vz_oxygen_m_per_s avg_water_molecules\n');
    for i = 1:numel(raw.y_center_A)
        fprintf(fid, '%d %.12g %.12g %.12g %.12g\n', i, raw.y_center_A(i), ...
            result.vz_profile_water_A_per_fs(i) * 1.0e5, ...
            result.vz_profile_oxygen_A_per_fs(i) * 1.0e5, ...
            result.avg_water_molecules_per_bin(i));
    end

    clear cleanup;
end
