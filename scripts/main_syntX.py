""" Main module for NICER J0740 <- X-PSI v0.7.5 ST-U. """
from __future__ import print_function, division

import argparse
import os
import numpy as np
import math
import time

import xpsi
from xpsi.Parameter import Derive
from xpsi.global_imports import gravradius

from CustomInstrument_py3 import CustomInstrument
from CustomSignal import CustomSignal
from CustomInterstellar import CustomInterstellar
from CustomPhotosphere import CustomPhotosphere
from CustomPrior_GLS_compressed_scaling_syntX import CustomPrior

# fixing numpy seed (fixing multinest seed in runtime params)
np.random.seed(xpsi._rank+10)

# paths to instrument files
NICER_rsp_path="../../J0740/J0740_products/W23/GAMMA_PSRJ0740+6620_RSPMatrix_Under100_Jun082022_Final_Ascii_v1.txt"
NICER_channels_path="../../J0740/J0740_products/W23/GAMMA_PSRJ0740+6620_RSPEBOUNDS_Under100_Jun082022_Final_Ascii_v1.txt"
PN_arf_path="../../J0740/J0740_products/XMM/PN/j0740_pn_arf.txt"
PN_rmf_path="../../J0740/J0740_products/XMM/PN/pn_rmf_full.txt"
PN_channels_path="../../J0740/J0740_products/XMM/PN/pn_energy_bounds.txt"
PN_background_path="../../J0740/J0740_products/XMM/PN/pntffg_blanksky_spec.txt"
MOS1_arf_path="../../J0740/J0740_products/XMM/MOS1/j0740_mos1_arf.txt"
MOS1_rmf_path="../../J0740/J0740_products/XMM/MOS1/mos1_rmf_full.txt"
MOS1_channels_path="../../J0740/J0740_products/XMM/MOS1/mos1_energy_bounds.txt"
MOS1_background_path="../../J0740/J0740_products/XMM/MOS1/m1tffg_blanksky_spec.txt"
MOS2_arf_path="../../J0740/J0740_products/XMM/MOS2/j0740_mos2_arf.txt"
MOS2_rmf_path="../../J0740/J0740_products/XMM/MOS2/mos2_rmf_full.txt"
MOS2_channels_path="../../J0740/J0740_products/XMM/MOS2/mos2_energy_bounds.txt"
MOS2_background_path="../../J0740/J0740_products/XMM/MOS2/m2tffg_blanksky_spec.txt"
attenuation_path="../../J0740/J0740_products/interstellar_phot_frac.txt"
atmosphere_path="../../J0740/J0740_products/nsx_H_v200804.out"

expo_gamma = 2733812.0
expo_PN = 6.80873046875e3
expo_MOS1 = 1.795957421875e4
expo_MOS2 = 1.8680734375e4

alpha_values = dict(alpha = 1.0)

# add sampling specific arguments 
parser = argparse.ArgumentParser()

parser.add_argument('--multinest', action='store_true',
                    help='Launch MultiNest sampler. Takes precedence.')
parser.add_argument('--ultranest', action='store_true',
                    help='Launch UltraNest sampler.')
parser.add_argument('--resume', action='store_true',
                    help='Resume sampling?')

# multinest sampling parameters 
parser.add_argument('--LP', action="store", required=False, dest="live_points", type=int,
                    help="Specify the number of live points for Multinest.")
parser.add_argument('--SE', action="store", required=False, dest="sampling_efficiency", type=float,
                    help="Specify the sampling efficiency for Multinest")

# ultranest parameters
parser.add_argument('--min_lp', action="store", required=False, dest="min_lp", type=int,
                    help="Specify the minimum number of live points for UltraNest.")
parser.add_argument('--use_stepsampler', action=argparse.BooleanOptionalAction, required=False, dest="use_stepsampler",
                    type=bool, help="Specify whether to use the Ultranest stepsampler or not (--no-use_stepsampler)")
parser.add_argument('--nsteps', action="store", required=False, dest="nsteps", type=int, 
                    help="Specify the number of steps for the UltraNest step sampler.")
parser.add_argument('--frac_remain', action="store", required=False, dest="frac_remain", type=float,
                    help="Specify the fraction that is left in the remainder after integration for UltraNest.")
parser.add_argument('--log_dir', action="store", required=False, dest="log_dir", type=str,
                    help="Specify the directory of the output files for UltraNest.")

# sample number of synthetic datas
parser.add_argument('--samp_num', action="store", required=False, dest="samp_num", type=int,
                    help="Specify the sample number of the synthetic dataset for the PP-plot you want to sample.")

args = parser.parse_args()

# load synthetic data based on the sample number  
filepath = "../Data_syntX/syndat_overview.txt"
data = np.loadtxt(filepath)
p = list(data[args.samp_num-1, :-1]) # samp_num-1, because syntX1 corresponds to row 0 in overview file 
noise_seed = int(data[args.samp_num-1, -1])

print(f"True parameter vector for {args.samp_num}:", p)

NICER_matrix_path = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_NICER_seed{noise_seed}_realisation.dat"
PN_spectrum_path = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_PN_seed{noise_seed}_realisation.dat"
MOS1_spectrum_path = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_MOS1_seed{noise_seed}_realisation.dat"
MOS2_spectrum_path = f"../Data_syntX/synt{args.samp_num}/synthetic{args.samp_num}_MOS2_seed{noise_seed}_realisation.dat"

### INTERSTELLAR ###
interstellar = CustomInterstellar.from_SWG(attenuation_path,
                        bounds = dict(column_density = (0.0,10.0)))
### INSTRUMENT ###
class namespace():
    pass

## NICER ##
NICER = namespace()
NICER.instrument = CustomInstrument.NICER_XTI(bounds = {},
                        values = alpha_values,
                        RSP = NICER_rsp_path,
                        max_input = 1250,
                        max_channel = 150,
                        min_input = 4,
                        min_channel = 30,
                        channel_edges = NICER_channels_path,
                        prefix = 'XTI')

## XMM PN ##
PN = namespace()
PN.instrument = CustomInstrument.XMM_PN(bounds = {},
                        values = alpha_values,
                        ARF = PN_arf_path,
                        RMF = PN_rmf_path,
                        max_input = 1194,
                        max_channel = 299,
                        min_input = 0,
                        min_channel = 57,
                        channel_edges = PN_channels_path,
                        prefix = 'PN')

## XMM MOS1 ##
MOS1 = namespace()
MOS1.instrument = CustomInstrument.XMM_MOS1(bounds = {},
                        values = alpha_values,
                        ARF = MOS1_arf_path,
                        RMF = MOS1_rmf_path,
                        max_input = 594,
                        max_channel = 100,
                        min_input = 2, 
                        min_channel = 20,
                        channel_edges = MOS1_channels_path,
                        prefix = 'MOS1')

## XMM MOS2 ##
MOS2 = namespace()
MOS2.instrument = CustomInstrument.XMM_MOS2(bounds = {},
                        values = alpha_values,
                        ARF = MOS2_arf_path,
                        RMF = MOS2_rmf_path,
                        max_input = 594,
                        max_channel = 100,
                        min_input = 2, 
                        min_channel = 20,
                        channel_edges = MOS2_channels_path,
                        prefix = 'MOS2')

### DATA ###
counts_NICER = np.loadtxt(NICER_matrix_path, dtype=np.double)
NICER.data = xpsi.Data(counts_NICER,
                        channels=np.arange(30, 150),
                        phases=np.linspace(0.0, 1.0, 33),
                        first=0,
                        last=119,
                        exposure_time=expo_gamma)

def get_counts_XMM(event_list_path):
    events = np.loadtxt(event_list_path, dtype=np.double)
    counts = np.zeros((len(events),1))
    counts[:,0] = events 

    return counts 

PN.data = xpsi.Data(get_counts_XMM(PN_spectrum_path),
                        channels=PN.instrument.channels,
                        phases=np.array([0.0, 1.0]),
                        first=0,
                        last=len(PN.instrument.channels) - 1,
                        exposure_time=expo_PN)

MOS1.data = xpsi.Data(get_counts_XMM(MOS1_spectrum_path),
                        channels=MOS1.instrument.channels,
                        phases=np.array([0.0, 1.0]),
                        first=0,
                        last=len(MOS1.instrument.channels) - 1,
                        exposure_time=expo_MOS1)

MOS2.data = xpsi.Data(get_counts_XMM(MOS2_spectrum_path),
                        channels=MOS2.instrument.channels,
                        phases=np.array([0.0, 1.0]),
                        first=0,
                        last=len(MOS2.instrument.channels) - 1,
                        exposure_time=expo_MOS2)

### BACKGROUND ###
def determine_support(spectrum):
    """Determine the support, a.k.a. the upper and lower limit on the background,
    for a given background spectrum.
    """
    # vector than includes vector of prior background limits
    support = np.zeros((len(spectrum), 2), dtype=np.double)
    support[:,0] = spectrum - 4.0 *  np.sqrt(spectrum) # lower limit
    support[support[:,0] < 0.0, 0] = 0.0
    support[:,1] = spectrum + 4.0 * np.sqrt(spectrum) # upper limit 

    for i in range(support.shape[0]):
        if support[i,1] == 0.0:
            for j in range(1, support.shape[0]):
                if i+j < support.shape[0] and support[i+j,1] > 0.0:
                    support[i,1] = support[i+j,1]
                    break
                elif i-j >= 0 and support[i-j,1] > 0.0:
                    support[i,1] = support[i-j,1]
                    break

    return support

bkg_spectrum_PN = np.loadtxt(PN_background_path,
                        skiprows=3,
                        usecols=1,
                        dtype=np.double)[57:299]

bkg_spectrum_MOS1 = np.loadtxt(MOS1_background_path,
                        skiprows=3,
                        usecols=1,
                        dtype=np.double)[20:100]

bkg_spectrum_MOS2 = np.loadtxt(MOS2_background_path,
                        skiprows=3,
                        usecols=1,
                        dtype=np.double)[20:100]

# this is blank sky background in units of photons and has more photons 
# than pulsar observation so it needs to be rescaled 
support_PN = determine_support(bkg_spectrum_PN)
support_PN *= (PN.data.exposure_time / 4.51098e5) / 0.9212 # exposure ratio / BACKSCAL (= diff in detected area in the sky between background and observation)
support_PN /= PN.data.exposure_time # divide by exposure time to get count rate 

support_MOS1 = determine_support(bkg_spectrum_MOS1)
support_MOS1 *=  (MOS1.data.exposure_time / 1.57623e6) / 1.074 
support_MOS1 /= MOS1.data.exposure_time 

support_MOS2 = determine_support(bkg_spectrum_MOS2)
support_MOS2 *= (MOS2.data.exposure_time / 1.51256e6) / 1.260 
support_MOS2 /= MOS2.data.exposure_time 

### SIGNAL ###
NICER.signal = CustomSignal(data = NICER.data,
                        instrument = NICER.instrument,
                        interstellar = interstellar,
                        support=None,                                   
                        cache = False,
                        workspace_intervals = 1000,
                        epsrel = 1.0e-8,
                        epsilon = 1.0e-3,
                        sigmas = 10.0)

PN.signal = CustomSignal(data = PN.data,
                        instrument = PN.instrument,
                        interstellar = interstellar,
                        support = support_PN,
                        cache = False,
                        workspace_intervals = 1000,
                        epsrel = 1.0e-8,
                        epsilon = 1.0e-3,
                        sigmas = 10.0)

MOS1.signal = CustomSignal(data = MOS1.data,
                        instrument = MOS1.instrument,
                        interstellar = interstellar,
                        support = support_MOS1,
                        cache = False,
                        workspace_intervals = 1000,
                        epsrel = 1.0e-8,
                        epsilon = 1.0e-3,
                        sigmas = 10.0)

MOS2.signal = CustomSignal(data = MOS2.data,
                        instrument = MOS2.instrument,
                        interstellar = interstellar,
                        support = support_MOS2,
                        cache = False,
                        workspace_intervals = 1000,
                        epsrel = 1.0e-8,
                        epsilon = 1.0e-3,
                        sigmas = 10.0)

signals = [[],]
signals[0].append(NICER.signal)
signals[0].append(PN.signal)
signals[0].append(MOS1.signal)
signals[0].append(MOS2.signal)

### SPACETIME ###
bounds_spacetime = dict(mass = (None, None),
                        radius = (3.0*gravradius(1.0), 16.0),
                        distance = (None, None),
                        cos_inclination = (None, None))

spacetime = xpsi.Spacetime(bounds_spacetime, dict(frequency = 346.53637))

### HOTSPOTS ###
bounds_primary = dict(super_colatitude = (0.001, math.pi - 0.001),
                        super_radius = (0.001, math.pi/2.0 - 0.001),
                        phase_shift = (-0.5, 0.5),
                        super_temperature = (5.1, 6.8))

primary = xpsi.HotRegion(bounds=bounds_primary,
                        values={},
                        symmetry=True,
                        omit=False,
                        cede=False,
                        concentric=False,
                        sqrt_num_cells=18, # low resolution, instead of 32 
                        min_sqrt_num_cells=10, 
                        max_sqrt_num_cells=32, # low resolution, instead of 64  
                        num_leaves=32, # low resolution, instead of 64
                        num_rays=512,
                        is_secondary=False,
                        image_order_limit=3,
                        atm_ext='Num4D',
                        prefix='p')

bounds_secondary = dict(super_colatitude = (0.001, math.pi - 0.001),
                        super_radius = (0.001, math.pi/2.0 - 0.001),
                        phase_shift = (-0.5, 0.5),
                        super_temperature = (5.1, 6.8))

secondary = xpsi.HotRegion(bounds=bounds_secondary,
                        values={},
                        symmetry=True,
                        omit=False,
                        cede=False,
                        concentric=False,
                        sqrt_num_cells=18,
                        min_sqrt_num_cells=10,
                        max_sqrt_num_cells=32,
                        num_leaves=32,
                        num_rays=512,
                        is_antiphased=True,
                        image_order_limit=3, 
                        atm_ext='Num4D', 
                        prefix='s')

hot = xpsi.HotRegions((primary, secondary))

### PHOTOSPHERE ###
photosphere = CustomPhotosphere(hot = hot, 
                        elsewhere = None,
                        values=dict(mode_frequency = spacetime['frequency']))

photosphere.hot_atmosphere = atmosphere_path # atmosphere: comment out for BB

### STAR ###
star = xpsi.Star(spacetime = spacetime, photospheres = photosphere) 

### PRIOR ###
prior = CustomPrior()

### LIKELIHOOD ### 
likelihood = xpsi.Likelihood(star = star, signals = signals,
                        num_energies = 32, # low resolution, instead of 128
                        threads = 1,
                        externally_updated = True, # needed for inference
                        prior = prior)

start = time.time()
likelihood.check(None, [-2.8124288108e+04], 1.0e-6,
                physical_points=[p]) 
print("Likelihood check took:", time.time()-start)


if __name__ == '__main__': 
    if args.ultranest: 
        wrapped_params = [False] * len(likelihood)
        wrapped_params[likelihood.index('p__phase_shift')] = True
        wrapped_params[likelihood.index('s__phase_shift')] = True

        if not args.resume:
            args.resume = 'subfolder'

        sampler_params = {'vectorized':False,
                        'wrapped_params': wrapped_params,
                        'log_dir':args.log_dir,
                        'resume':args.resume} 

        runtime_params = {'show_status':True, 
                        'min_num_live_points':args.min_lp,
                        'frac_remain':args.frac_remain} 
        
        stepsampler_params = {'nsteps':args.nsteps}

        # track sampling time 
        start = time.time()
        sampler = xpsi.Sample.ultranested(likelihood, 
                        prior, 
                        sampler_params, 
                        runtime_params, 
                        args.use_stepsampler, 
                        stepsampler_params)
        print('Sampling took', (time.time()-start)/60, 'minutes')

    elif args.multinest: 
        wrapped_params = [0] * len(likelihood)
        wrapped_params[likelihood.index('p__phase_shift')] = 1
        wrapped_params[likelihood.index('s__phase_shift')] = 1

        # make folder for output and raise OSError if it already exists
        output_dir = f"../Output_Multinest/syntX/stu_nlive{args.live_points}_eff{args.sampling_efficiency}_NSX_syntX{args.samp_num}/"
        os.makedirs(output_dir, exist_ok=True)

        runtime_params = {'resume': args.resume,
                        'importance_nested_sampling': False,
                        'multimodal': False,
                        'n_clustering_params': None,
                        'outputfiles_basename': f"{output_dir}stu_nlive{args.live_points}_eff{args.sampling_efficiency}_NSX_syntX{args.samp_num}",
                        'n_iter_before_update': 100,
                        'n_live_points': args.live_points,
                        'sampling_efficiency': args.sampling_efficiency,
                        'const_efficiency_mode': False,
                        'wrapped_params': wrapped_params,
                        'evidence_tolerance': 0.1,
                        'max_iter': -1, 
                        'verbose': True,
                        'seed':1}

        # track sampling time 
        start = time.time()
        xpsi.Sample.nested(likelihood, prior, **runtime_params)
        print('Sampling took', (time.time()-start)/60, 'minutes')
