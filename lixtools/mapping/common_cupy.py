import cupy as cp
import numpy as np
import h5py

def cupy_nanquantile_3d(arr: cp.ndarray, q, axis: int = 0) -> cp.ndarray:
    """
    Code provided by Gemini
    Computes multiple quantiles along a given axis of a 3D CuPy array, ignoring NaNs.

    Matches numpy.nanquantile(..., method='linear') output shape: (len(q), d1, d2)
    when q is a sequence, or (d1, d2) when q is a scalar.
    """
    q_arr = cp.asarray(q, dtype=arr.dtype)
    is_scalar = (q_arr.ndim == 0)
    q_1d = cp.atleast_1d(q_arr)  # Shape: (num_q,)

    # 1. Move target axis to front -> shape: (N, d1, d2)
    a = cp.moveaxis(arr, axis, 0)
    _, d1, d2 = a.shape

    # 2. Sort once along axis 0 (NaNs move to the end)
    a_sorted = cp.sort(a, axis=0)

    # 3. Count valid elements -> shape: (d1, d2)
    valid_counts = cp.sum(~cp.isnan(a_sorted), axis=0)

    # 4. Broadcast fractional indices -> shape: (num_q, d1, d2)
    max_idx = cp.maximum(valid_counts - 1, 0)[None, :, :]
    virtual_idx = max_idx * q_1d[:, None, None]

    lo = cp.floor(virtual_idx).astype(cp.int64)
    hi = cp.ceil(virtual_idx).astype(cp.int64)
    fraction = virtual_idx - lo

    # 5. Gather values using broadcasted grid indices -> shape: (num_q, d1, d2)
    grid_1 = cp.arange(d1)[None, :, None]
    grid_2 = cp.arange(d2)[None, None, :]

    val_lo = a_sorted[lo, grid_1, grid_2]
    val_hi = a_sorted[hi, grid_1, grid_2]

    # 6. Interpolate and mask all-NaN slices
    result = val_lo + (val_hi - val_lo) * fraction
    result = cp.where(valid_counts[None, :, :] == 0, cp.nan, result)

    # Squeeze leading dimension if input q was a single scalar
    return result[0] if is_scalar else result

def get_isotropic_q_data(dt, q_range=[0.01, 2.5], ext="", save_to_overall=True,
                         ref_trans=5000, subtract_bkg=False, debug=True):
    """ 
    Extract isotropic component from the q-phi intensity maps
    this is much faster than the Dask version

    Currently not checking for GPU memory
    
    subtract_bkg is based on histogram of integrated intensity of the scattering profiles 
    the first non-zero bin is considered background
    the averaged background is then subtracted
    
    """        
    qgrid = dt.get_h5_attr(f"{dt.samples[0]}/qphi", 'xc')
    qidx = ((qgrid>=q_range[0])&(qgrid<=q_range[1]))
    Iqs = {}

    qphi_grp="merged"
    with h5py.File(dt.fn, "r", swmr=True) as fh5:
        for sn in dt.samples:
            print(f"processing {sn} ...    \r", end='')
            phiN = fh5[f'{sn}/qphi/{qphi_grp}/d'].shape[-2]
            Iqphi = cp.array(fh5[f'{sn}/qphi/{qphi_grp}/d'])
            trans_data = fh5[f'{sn}/attrs/transmitted'][:Iqphi.shape[0]]/ref_trans    # issue with transmitted data being too long
            trans_data[trans_data<=0] = 1.0     # avoid non-sensical trans values
        
            # apply symmetry
            dm = fh5[f'{sn}/qphi/{qphi_grp}/d'][0]
            Np = int(dm.shape[0]/2)
            w0 = cp.zeros_like(dm, dtype=np.int8)
            w0[~np.isnan(dm)] = 1
            w = w0 + cp.vstack([w0[Np:,:], w0[:Np,:]])
            Iqphi1 = cp.nansum(cp.array([Iqphi, cp.concatenate([Iqphi[:,Np:,:], Iqphi[:,:Np,:]], axis=1)]), axis=0) / w
        
            Iq = cupy_nanquantile_3d(Iqphi1, [0.04, 0.05, 0.06, 0.08, 0.1, 0.2, 0.5], axis=1)
            Iq[Iq<=0] = cp.nan
            Iq0 = cp.nanmedian(Iq, axis=0)
            Iq1 = cp.nanmean(Iqphi1, axis=1)
            nidx = cp.isnan(Iq0)
            Iq0[nidx] = Iq1[nidx]
            Iqs[sn] = Iq0.get()/trans_data[:, None]
            del Iqphi,Iqphi1,Iq,Iq0,Iq1
            cp.get_default_memory_pool().free_all_blocks()

    print()
    
    nm = f"Iq{ext}"
    if save_to_overall:
        sns = ['overall']
    else:
        sns = dt.samples
    
    iso_grp = "isotropic"
    for sn in sns:
        if sn=='overall':
            data = np.concatenate([Iqs[_][:,qidx] for _ in sorted(dt.samples)])
        else:
            data = Iqs[sn][:,qidx]

        if subtract_bkg:
            ds1 = np.sum(data, axis=1)
            hh,bb = np.histogram(ds1, bins=100)
            bkg_thresh = bb[1:][hh>0][1]
            didx = (ds1<=bkg_thresh)
            bkg = np.average(data[didx,:], axis=0)
            data -= bkg
        
        dt.add_proc_data(sn, nm, iso_grp, data)
        dt.save_data(sn, nm, iso_grp)
        dt.set_h5_attr(f"{sn}/{nm}/{iso_grp}", "qgrid", qgrid[qidx]) 
        if subtract_bkg:
            dt.set_h5_attr(f"{sn}/{nm}/{iso_grp}", "bkg_thresh", bkg_thresh)  # this also indicates bkg subtraction has been done
        else:
            dt.del_h5_attr(f"{sn}/{nm}/{iso_grp}", "bkg_thresh")