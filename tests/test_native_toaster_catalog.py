from copy import deepcopy
import pytest
from robodojo_runtime.native_toaster_catalog import ToasterCatalog


def layout(model):
    return {'Articulation': {'toaster': [{'category':'toaster','category_idx':model,'label':'toaster',
             'scale':[1,1,1],'physics':{'type':'articulation','mass':.1},'visual':{},
             'default_pos':[0,0,1],'default_ori':[1,0,0,0]}]}}


@pytest.mark.parametrize('task,models',[('make_toast',(0,1)),('make_toast_random',(2,4))])
def test_model_inventory_and_exact_selection(task,models):
    first,second=map(layout,models)
    catalog=ToasterCatalog(task,[first,second])
    assert catalog.select(first)==models[0] and catalog.inactive_models(first)=={models[1]}
    moved=deepcopy(first);moved['Articulation']['toaster'][0]['default_pos']=[4,5,6]
    assert catalog.select(moved)==models[0]
    changed=deepcopy(first);changed['Articulation']['toaster'][0]['physics']['mass']=.2
    with pytest.raises(ValueError):catalog.select(changed)
    changed=deepcopy(first);changed['Articulation']['toaster'][0]['label']='wrong'
    with pytest.raises(ValueError):catalog.select(changed)
    changed=deepcopy(first);changed['Articulation']['toaster'][0]['default_pos'][0]=float('nan')
    with pytest.raises(ValueError):catalog.select(changed)
    with pytest.raises(ValueError):ToasterCatalog(task,[first,second,changed])
    with pytest.raises(ValueError):ToasterCatalog(task,[first])
    with pytest.raises(ValueError):ToasterCatalog(task,[first,second,layout(999)])


def test_no_other_task_or_multi_actor_layout_is_accepted():
    with pytest.raises(ValueError):ToasterCatalog('fill_egg_holder',[layout(0),layout(1)])
    bad=layout(0);bad['Articulation']['toaster'].append(deepcopy(bad['Articulation']['toaster'][0]))
    with pytest.raises(ValueError):ToasterCatalog('make_toast',[bad,layout(1)])
