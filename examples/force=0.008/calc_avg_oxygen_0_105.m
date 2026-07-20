% calc_avg_oxygen_0_105.m
% Count O atoms in 0 <= z < 105 A for each frame in water_flow.xyz,
% then average only over the final 100 ps of the trajectory.
% The script streams the XYZ file, so it can handle large trajectories.

clear;
clc;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end

xyz_file = fullfile(script_dir, 'water_flow.xyz');

z_min = 0.0;
z_max = 105.0;
target_species = 'O';
steady_window_ps = 100.0;
force_per_oxygen_eV_per_A = 0.008;
total_wall_area_A2 = 3864.0;
eV_per_A3_to_MPa = 160217.66208;

fid = fopen(xyz_file, 'r');
if fid < 0
    error('Cannot open %s', xyz_file);
end
cleanup = onCleanup(@() fclose(fid));

frame_counts = zeros(1000, 1);
frame_times = nan(1000, 1);
frame_index = 0;

while true
    atom_count_line = fgetl(fid);
    if ~ischar(atom_count_line)
        break;
    end

    atom_count_line = strtrim(atom_count_line);
    if isempty(atom_count_line)
        continue;
    end

    number_of_atoms = str2double(atom_count_line);
    if ~isfinite(number_of_atoms) || number_of_atoms <= 0 || floor(number_of_atoms) ~= number_of_atoms
        error('Invalid atom count at frame %d: %s', frame_index + 1, atom_count_line);
    end

    header = fgetl(fid);
    if ~ischar(header)
        warning('Ignoring incomplete trailing frame %d: missing header.', frame_index + 1);
        break;
    end

    count_in_region = 0;
    complete_frame = true;
    for atom_i = 1:number_of_atoms
        line = fgetl(fid);
        if ~ischar(line)
            warning('Ignoring incomplete trailing frame %d: missing atom line %d of %d.', ...
                frame_index + 1, atom_i, number_of_atoms);
            complete_frame = false;
            break;
        end

        if ~isempty(line) && line(1) == target_species
            values = sscanf(line(2:end), '%f', 3);
            if numel(values) >= 3
                z = values(3);
                if z >= z_min && z < z_max
                    count_in_region = count_in_region + 1;
                end
            end
        end
    end
    if ~complete_frame
        break;
    end

    frame_index = frame_index + 1;
    if frame_index > numel(frame_counts)
        frame_counts = [frame_counts; zeros(numel(frame_counts), 1)]; %#ok<AGROW>
        frame_times = [frame_times; nan(numel(frame_times), 1)]; %#ok<AGROW>
    end

    frame_counts(frame_index) = count_in_region;
    frame_times(frame_index) = parse_frame_time(header);

end

frame_counts = frame_counts(1:frame_index);
frame_times_fs = frame_times(1:frame_index);
frame_times_ps = frame_times_fs * 1.0e-3;

if frame_index == 0
    error('No frames were found in %s', xyz_file);
end

has_header_times = all(isfinite(frame_times_ps));
if has_header_times
    steady_end_ps = frame_times_ps(end);
    steady_start_ps = steady_end_ps - steady_window_ps;
    steady_indices = frame_times_ps >= steady_start_ps & frame_times_ps <= steady_end_ps;
else
    warning(['Frame times could not be read from all headers. ', ...
             'Using all frames because the final 100 ps cannot be identified.']);
    steady_end_ps = NaN;
    steady_start_ps = NaN;
    steady_indices = true(size(frame_counts));
end

steady_frame_counts = frame_counts(steady_indices);
steady_frame_times_ps = frame_times_ps(steady_indices);
steady_frames = numel(steady_frame_counts);
if steady_frames == 0
    error('No frames found in the final %.12g ps window.', steady_window_ps);
end

average_count = mean(steady_frame_counts);
friction_shear_stress_eV_per_A3 = ...
    force_per_oxygen_eV_per_A * average_count / total_wall_area_A2;
friction_shear_stress_MPa = friction_shear_stress_eV_per_A3 * eV_per_A3_to_MPa;

fprintf('Steady average O count: %.12g\n', average_count);
fprintf('Friction shear stress: %.12g MPa\n', friction_shear_stress_MPa);

function time_fs = parse_frame_time(header)
    time_fs = NaN;
    tokens = regexp(header, 'Time=([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)', 'tokens', 'once');
    if ~isempty(tokens)
        time_fs = str2double(tokens{1});
    end
end
