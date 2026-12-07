"""Pure inventory for the benchmark-only multi-model native laptop pool.

A catalog is only a precondition: it does not create or park any actor and does
not establish GPU, contact or task equivalence.
"""
from copy import deepcopy
from collections.abc import Sequence
import math

from robodojo_runtime.native_articulation_rebind import _identity

EXPECTED_MODELS = {'store_laptop_and_headphones_random': frozenset({1, 2, 3})}


def record(layout):
    art=layout.get('Articulation', {})
    if set(art)!={'laptop'} or len(art['laptop'])!=1:
        raise ValueError('Expected exactly one native laptop')
    result=art['laptop'][0]
    if (result.get('category')!='laptop' or result.get('label')!='laptop'
            or type(result.get('category_idx')) is not int
            or result.get('physics',{}).get('type')!='articulation'):
        raise ValueError('Invalid native laptop identity')
    for key,size in (('default_pos',3),('default_ori',4)):
        value=result.get(key)
        if not isinstance(value,Sequence) or isinstance(value,(str,bytes)) or len(value)!=size or not all(
                isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in value):
            raise ValueError('Invalid native laptop '+key)
    if not any(result['default_ori']):raise ValueError('Invalid native laptop quaternion')
    return result


class LaptopCatalog:
    """Enforce exactly one frozen configuration per supported model."""
    def __init__(self,task,layouts):
        if task not in EXPECTED_MODELS or not layouts:
            raise ValueError('Unsupported or empty native laptop task')
        self.task=task
        self.models={}
        self.identities={}
        for layout in layouts:
            item=record(layout);model=item['category_idx'];identity=_identity(item)
            if model in self.identities and self.identities[model]!=identity:
                raise ValueError('Laptop model has multiple authored configurations')
            self.identities[model]=identity
            self.models.setdefault(model,deepcopy(item))
        if set(self.models)!=EXPECTED_MODELS[task]:
            raise ValueError('Native laptop model inventory differs')

    def select(self,layout):
        item=record(layout);model=item['category_idx']
        if model not in self.models or _identity(item)!=self.identities[model]:
            raise ValueError('Laptop layout is not in the frozen catalog')
        return model

    def inactive_models(self,layout):
        return frozenset(self.models)-{self.select(layout)}
