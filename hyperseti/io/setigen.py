from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np

from ..dimension_scale import TimeScale, DimensionScale
from ..data_array import DataArray

if TYPE_CHECKING:
    import setigen as stg

def from_setigen(stg_frame: stg.Frame) -> DataArray:
    """ Create a DataArray from a setigen Frame object 
    
    Args:
        stg_frame (setigen.Frame): Setigen frame object
    
    Returns a DataArray object generated from setigen.
    """

    data  = np.expand_dims(stg_frame.data, axis=1)

    attrs = {'name': 'setigen',
            'source': 'setigen data'}

    dims  = ('time', 'beam_id', 'frequency')
    scales = {
        'time':      TimeScale('time', stg_frame.ts[0], stg_frame.dt, 
                               data.shape[0], time_format='unix', time_delta_format='sec'),
        'beam_id':   DimensionScale('beam_id', 0, 1, data.shape[1], units=''),
        'frequency': DimensionScale('frequency', stg_frame.fch1, stg_frame.df, 
                                    data.shape[2], units='Hz')
    }
    
    d = DataArray(data.astype('float32'), dims, scales, attrs, units='counts')
    return d


