from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np

from ..core.data_array import DataArray
from ..core.dimension_scale import TimeScale, DimensionScale

if TYPE_CHECKING:
    import setigen as stg

def from_setigen(stg_frame: stg.Frame) -> DataArray:
    """ Create a DataArray from a setigen Frame object 
    
    Args:
        stg_frame (setigen.Frame): Setigen frame object
    
    Returns:
        DataArray: the frame's data as float32, starting at ``frame.t_start`` (setigen's
        default is the time the frame was made) and named after ``frame.source_name``.

    setigen keeps ``frame.data`` in increasing frequency order whatever ``frame.ascending``
    says (``frame.fs`` is increasing, and ``frame.get_frequency(i) == frame.fs[i]``);
    ``ascending`` only says whether ``fch1`` is the lowest or the highest frequency. The
    frequency axis therefore starts at ``frame.fs[0]`` with step ``+df``, so channel ``i``
    has setigen's frequency ``frame.get_frequency(i)``.
    """

    data  = np.expand_dims(stg_frame.data, axis=1)

    attrs = {'name': 'setigen',
            'source': stg_frame.source_name}

    dims  = ('time', 'beam_id', 'frequency')
    scales = {
        'time':      TimeScale('time', stg_frame.t_start + stg_frame.ts[0], stg_frame.dt,
                               data.shape[0], time_format='unix', time_delta_format='sec'),
        'beam_id':   DimensionScale('beam_id', 0, 1, data.shape[1], units=''),
        # Channel 0 is the lowest frequency (fs[0]), not fch1 (the highest when not ascending)
        'frequency': DimensionScale('frequency', float(stg_frame.fs[0]), stg_frame.df,
                                    data.shape[2], units='Hz')
    }
    
    d = DataArray(data.astype('float32'), dims, scales, attrs, units='counts')
    return d


