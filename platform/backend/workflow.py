"""固定工作流契约：节点映射、参数边界、模型标识与结构指纹。

服务端只向契约声明的输入节点写入参数，工作流或模型文件变化时契约校验失败，
避免参数被静默写入错误节点或使用未声明的权重。
模型差异（工作流文件、权重名、步数、画幅）由 models.py 的档案提供。
"""
import hashlib
import json
import re
from pathlib import Path

from . import models as model_catalog

# 参数 -> 允许写入的节点与输入名（各档案的工作流保持一致）
PARAM_NODES = {
    'positive_prompt': ('4', 'text'),
    'negative_prompt': ('5', 'text'),
    'seed': ('8', 'seed'),
    'steps': ('8', 'steps'),
    'width': ('6', 'width'),
    'height': ('6', 'height'),
    'batch_size': ('6', 'batch_size'),
    'filename_prefix': ('10', 'filename_prefix'),
}
OUTPUT_NODE = '10'

# 默认档案的常量，保留给需要静态引用的代码与测试。
_DEFAULT = model_catalog.PROFILES[model_catalog.DEFAULT_PROFILE]
WORKFLOW_FILE = _DEFAULT['workflow_file']
WORKFLOW_VERSION = _DEFAULT['workflow_version']
MODEL_ID = _DEFAULT['model_id']
MODEL_NODES = _DEFAULT['model_nodes']
ALLOWED_STEPS = _DEFAULT['allowed_steps']


class WorkflowContractError(ValueError):
    """工作流文件缺失、结构或权重与契约不一致。"""


def _profile(profile=None):
    if profile is None:
        return model_catalog.current()
    if isinstance(profile, dict):
        return profile
    found = model_catalog.get(profile)
    if found is None:
        raise WorkflowContractError(f'未知的模型档案: {profile}')
    return found


def load_graph(root, profile=None):
    profile = _profile(profile)
    path = Path(root) / profile['workflow_file']
    try:
        graph = json.loads(path.read_text(encoding='utf-8-sig'))
    except OSError as exc:
        raise WorkflowContractError(f'工作流文件不可读: {profile["workflow_file"]}') from exc
    except ValueError as exc:
        raise WorkflowContractError(f'工作流文件不是合法 JSON: {profile["workflow_file"]}') from exc
    validate(graph, profile)
    return graph


def validate(graph, profile=None):
    profile = _profile(profile)
    if not isinstance(graph, dict):
        raise WorkflowContractError('工作流根节点必须是对象')
    for node_id, (class_type, field, expected) in profile['model_nodes'].items():
        node = graph.get(node_id)
        if not isinstance(node, dict) or node.get('class_type') != class_type:
            raise WorkflowContractError(f'节点 {node_id} 必须是 {class_type}')
        if node.get('inputs', {}).get(field) != expected:
            raise WorkflowContractError(f'节点 {node_id} 权重不是契约声明的 {expected}')
    latent_id, latent_class = profile['latent_node']
    if graph.get(latent_id, {}).get('class_type') != latent_class:
        raise WorkflowContractError(f'节点 {latent_id} 必须是 {latent_class}')
    for node_id, field in PARAM_NODES.values():
        inputs = graph.get(node_id, {}).get('inputs')
        if not isinstance(inputs, dict) or field not in inputs:
            raise WorkflowContractError(f'节点 {node_id} 缺少输入 {field}')
    if not isinstance(graph.get(OUTPUT_NODE), dict):
        raise WorkflowContractError(f'缺少输出节点 {OUTPUT_NODE}')
    return graph


def build_graph(root, job, profile=None):
    """校验业务参数并生成仅修改契约节点的执行图。"""
    profile = _profile(profile)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', job['id']):
        raise ValueError('Invalid job id')
    if type(job['steps']) is not int or job['steps'] not in profile['allowed_steps']:
        raise ValueError('Invalid steps')
    if type(job['seed']) is not int or not 0 <= job['seed'] <= 2**32 - 1:
        raise ValueError('Invalid seed')
    if not isinstance(job['prompt'], str) or not job['prompt'].strip() or len(job['prompt']) > 4000:
        raise ValueError('Invalid prompt')
    if not isinstance(job.get('negative_prompt', ''), str) or len(job.get('negative_prompt', '')) > 4000:
        raise ValueError('Invalid negative prompt')
    default_width, default_height = next(iter(profile['sizes'].values()))
    width, height = job.get('width', default_width), job.get('height', default_height)
    if type(width) is not int or type(height) is not int or (width, height) not in profile['sizes'].values():
        raise ValueError('Unapproved image dimensions')

    graph = load_graph(root, profile)
    graph[PARAM_NODES['positive_prompt'][0]]['inputs']['text'] = job['prompt']
    graph[PARAM_NODES['negative_prompt'][0]]['inputs']['text'] = job.get('negative_prompt', '')
    graph[PARAM_NODES['seed'][0]]['inputs'].update(seed=job['seed'], steps=job['steps'])
    graph[PARAM_NODES['width'][0]]['inputs'].update(width=width, height=height, batch_size=1)
    graph[PARAM_NODES['filename_prefix'][0]]['inputs']['filename_prefix'] = 'platform_' + job['id']
    return graph


def fingerprint(root, profile=None):
    """只对结构与模型取指纹，用户参数变化不改变一次部署的工作流指纹。"""
    profile = _profile(profile)
    graph = json.loads(json.dumps(load_graph(root, profile)))
    for node_id, field in PARAM_NODES.values():
        graph[node_id]['inputs'][field] = None
    payload = json.dumps({'version': profile['workflow_version'], 'model': profile['model_id'], 'graph': graph},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def metadata(root, profile=None):
    """一次提交需要留存的配置依据：版本、指纹和模型标识。"""
    profile = _profile(profile)
    return {'workflow_file': profile['workflow_file'], 'workflow_version': profile['workflow_version'],
            'workflow_fingerprint': fingerprint(root, profile), 'model_id': profile['model_id']}
