"""Optional integration helper for actual evaluator calls using numeric policy arrays.
The caller supplies a function returning the current policy arrays on every call.
Only the supplied parameters are checked, not arbitrary object state or RNG state.
"""
from contextlib import contextmanager
import numpy as np

@contextmanager
def unchanged_policy(read_parameters):
    before={name:np.array(value,copy=True) for name,value in read_parameters().items()}
    if not before:
        raise ValueError('Provide the actual policy parameter arrays')
    try:
        yield
    finally:
        after=read_parameters()
        if set(before)!=set(after):
            raise AssertionError('Policy parameter keys changed during evaluation')
        for key,old in before.items():
            new=np.asarray(after[key])
            if new.dtype!=old.dtype or new.shape!=old.shape:
                raise AssertionError(f'Policy parameter {key} changed shape/dtype')
            np.testing.assert_array_equal(old,new,err_msg=f'Policy parameter {key} changed during evaluation')
