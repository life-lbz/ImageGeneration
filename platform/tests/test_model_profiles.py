import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from backend import models, workflow
from test_api import env, login

ROOT = Path(__file__).resolve().parents[2]


def test_default_profile_is_moss():
    profile = models.current()
    assert profile['profile'] == 'moss'
    assert profile['allowed_steps'] == (8, 16, 20)
    assert profile['sizes']['16:9'] == (768, 432)


def test_qwen_profile_contract_and_graph():
    graph = workflow.load_graph(ROOT, 'qwen-image')
    assert graph['1']['class_type'] == 'UnetLoaderGGUF'
    assert graph['1']['inputs']['unet_name'] == 'qwen-image-Q5_K_M.gguf'
    assert graph['2']['class_type'] == 'CLIPLoaderGGUF'
    assert graph['2']['inputs']['clip_name'] == 'Qwen2.5-VL-7B-Instruct-Q5_K_M.gguf'
    assert graph['6']['class_type'] == 'EmptySD3LatentImage'
    job = {'id': 'profile-check', 'steps': 20, 'seed': 42, 'prompt': 'red teapot', 'width': 1344, 'height': 768}
    built = workflow.build_graph(ROOT, job, 'qwen-image')
    assert built['8']['inputs']['steps'] == 20
    assert built['6']['inputs'] == {'width': 1344, 'height': 768, 'batch_size': 1}
    assert workflow.metadata(ROOT, 'qwen-image')['workflow_version'] == 'qwen-image-gguf-q5-20step-v1'


def test_qwen_profile_rejects_moss_steps_and_sizes():
    with pytest.raises(ValueError):
        workflow.build_graph(ROOT, {'id': 'x', 'steps': 8, 'seed': 42, 'prompt': 'p'}, 'qwen-image')
    with pytest.raises(ValueError):
        workflow.build_graph(ROOT, {'id': 'x', 'steps': 20, 'seed': 42, 'prompt': 'p',
                                    'width': 512, 'height': 512}, 'qwen-image')


def test_public_profile_exposes_frontend_options():
    payload = models.public(models.get('qwen-image'))
    assert payload['steps'] == [20, 30]
    assert payload['sizes'] == {'1:1': [1024, 1024], '16:9': [1344, 768], '9:16': [768, 1344]}
    assert models.normalize_steps(8, models.get('qwen-image')) == 20


def test_api_exposes_model_profile(env):
    _, client = env
    login(client)
    payload = client.get('/api/model').json()
    assert payload['profile'] == 'moss'
    assert payload['steps'] == [8, 16, 20]
    assert payload['sizes']['1:1'] == [512, 512]
