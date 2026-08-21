import argparse
import sys
import numpy as np
import healpy as hp
from mpi4py import MPI
from DustFilaments.MagField import get_MagField
from DustFilaments.FilPop import get_FilPop
import time
import yaml

# We need to set the seed for the random generator in gsl

start_time_absolute = time.time_ns()

parser = argparse.ArgumentParser(description="Load parameters from a YAML file with defaults.")
parser.add_argument("input", help="indicate yaml file where all the inputs are defined")
args = parser.parse_args()

# Defaults for every optional parameter. Anything the yaml file sets overrides
# these; anything it does not set keeps the value below. Required parameters
# (nside, Nfil, size_box, ...) are deliberately absent, so a missing one still
# raises KeyError at the point of use rather than silently taking a default.
params = {
	"freqs": [353.0],
	"seed_population": 1234,
	"seed_magfield": 2345,
	"Npixels_magfield": 256,
	"skip_Bcube": False,
	"galactic_plane": False,
	"null_Gplane": False,
	"fixed_distance": False,
	"fixed_size": False,
	"random_fpol": True,
	"only_path": False,
	"asymmetry": False,
	"asymmetry_method": None,
	"fpol_template": None,
}

try:
	with open(args.input, 'r') as file:
		# safe_load is recommended for security when parsing YAML
		user_config = yaml.safe_load(file)
		# (check user_config is not None, in case of an empty YAML file)
		if user_config:
			params.update(user_config)
except FileNotFoundError:
	print(f"Error: The file '{args.input}' was not found.")
	sys.exit(1)
except yaml.YAMLError as exc:
	print(f"Error parsing YAML file:\n{exc}")
	sys.exit(1)

freq_array = np.array(params['freqs'],dtype=np.double)
Nfreqs = len(freq_array)

# the body of the script refers to these as bare names
seed_population  = int(params['seed_population'])
seed_magfield    = int(params['seed_magfield'])
Npixels_magfield = int(params['Npixels_magfield'])
skip_Bcube       = 1 if params['skip_Bcube'] else 0   # the C code wants an int
galactic_plane   = bool(params['galactic_plane'])
null_Gplane      = bool(params['null_Gplane'])
fixed_distance   = bool(params['fixed_distance'])
fixed_size       = bool(params['fixed_size'])
random_fpol      = bool(params['random_fpol'])
only_path        = bool(params['only_path'])
asymmetry        = bool(params['asymmetry'])
asymmetry_method = params['asymmetry_method'] if params['asymmetry_method'] in ('ALD','norm') else None
fpol_template    = params['fpol_template'] if params['fpol_template'] else None

# now make the population object

size_magfield = (Npixels_magfield,Npixels_magfield,Npixels_magfield,3)
Bcube = get_MagField(float(params['size_box']),Npixels_magfield,seed_magfield,path_cube=str(params['path_Bcube']),)

# Create the filament population object in rank 0
if asymmetry:
    if asymmetry_method=='ALD':
    	centers,angles,sizes,psi_LH, psi_LH_random,phi_LH,phi_LH_1,phi_LH_2,theta_LH,thetaH,thetaL,fpol0,beta_array,T_array,final_Nfils, filaments_mask, theta_a, fn_evaluated, mask_fils = get_FilPop(int(params['Nfil']), float(params['theta_LH_RMS']), float(params['size_ratio']), float(params['size_scale']), float(params['slope']), float(params['eta_eps']), float(params['eta_fpol']), Bcube, float(params['size_box']), seed_population, float(params['alpha']), float(params['beta']), int(params['nside']), str(params['beta_template']), str(params['T_template']), float(params['ell_limit']), float(params['sigma_rho']), dust_template=str(params['dust_template']), mask_file=str(params['mask_file']), galactic_plane=galactic_plane, null_Gplane=null_Gplane, fixed_distance=fixed_distance, fixed_size=fixed_size, random_fpol=random_fpol, fpol_template=fpol_template, asymmetry=asymmetry, asymmetry_method=asymmetry_method, kappa_asymmetry=float(params['kappa_asymmetry']), lambda_asymmetry=float(params['lambda_asymmetry']),)
    elif asymmetry_method=='norm':
        centers,angles,sizes,psi_LH, psi_LH_random,phi_LH,phi_LH_1,phi_LH_2,theta_LH,thetaH,thetaL,fpol0,beta_array,T_array,final_Nfils, filaments_mask, theta_a, fn_evaluated, mask_fils = get_FilPop(int(params['Nfil']), float(params['theta_LH_RMS']), float(params['size_ratio']), float(params['size_scale']), float(params['slope']), float(params['eta_eps']), float(params['eta_fpol']), Bcube, float(params['size_box']), seed_population, float(params['alpha']), float(params['beta']), int(params['nside']), str(params['beta_template']), str(params['T_template']), float(params['ell_limit']), float(params['sigma_rho']), dust_template=str(params['dust_template']), mask_file=str(params['mask_file']), galactic_plane=galactic_plane, null_Gplane=null_Gplane, fixed_distance=fixed_distance, fixed_size=fixed_size, random_fpol=random_fpol, fpol_template=fpol_template, asymmetry=asymmetry, asymmetry_method=asymmetry_method, center_asymmetry=float(params['center_asymmetry']), sigma_asymmetry=float(params['sigma_asymmetry']),)
    else:
        exit('No asymmetry method was chosen, exiting.')
else:
	centers, angles, sizes, psi_LH, thetaH, thetaL, fpol0, beta_array, T_array, final_Nfils, filaments_mask, theta_a, vecY = get_FilPop(int(params['Nfil']), float(params['theta_LH_RMS']), float(params['size_ratio']), float(params['size_scale']), float(params['slope']), float(params['eta_eps']), float(params['eta_fpol']), Bcube, float(params['size_box']), seed_population, float(params['alpha']), float(params['beta']), int(params['nside']), str(params['beta_template']), str(params['T_template']), float(params['ell_limit']), float(params['sigma_rho']), dust_template=str(params['dust_template']), mask_file=str(params['mask_file']), galactic_plane=galactic_plane, null_Gplane=null_Gplane, fixed_distance=fixed_distance, fixed_size=fixed_size, random_fpol=random_fpol, fpol_template=fpol_template)
print('finished with population')