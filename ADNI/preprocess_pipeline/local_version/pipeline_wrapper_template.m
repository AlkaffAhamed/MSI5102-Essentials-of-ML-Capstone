% List of open inputs
nrun = 1; % enter the number of runs here
jobfile = {'[___JOB_FILE___]'};
jobs = repmat(jobfile, 1, nrun);
inputs = cell(0, nrun);
for crun = 1:nrun
end
spm('defaults', 'PET');
spm_jobman('initcfg'); % Needed for Invalid input argument of type 'char'. Input must be a structure or a Java or COM object.
spm_jobman('run', jobs, inputs{:});
