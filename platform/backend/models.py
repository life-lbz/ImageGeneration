"""模型档案：工作流文件、权重节点、步数与画幅。

默认使用 MOSS-Image；设置环境变量 MOSS_MODEL_PROFILE=qwen-image 切换到 Qwen-Image。
业务代码统一从本模块读取模型参数，避免在多处重复写死。
"""
import os

PROFILES = {
    'moss': {
        'profile': 'moss',
        'display_name': 'MOSS-Image INT8',
        'workflow_file': 'workflow-api-8steps.json',
        'workflow_version': 'moss-image-8step-v1',
        'model_id': 'moss_image_sft_int8_convrot+qwen3.5_9b_w4a8_gptq+flux2-vae_small',
        # 节点 -> (class_type, 输入名, 期望权重文件名)
        'model_nodes': {
            '1': ('UNETLoader', 'unet_name', 'moss_image_sft_int8_convrot.safetensors'),
            '2': ('CLIPLoader', 'clip_name', 'qwen3.5_9b_w4a8_gptq.safetensors'),
            '3': ('VAELoader', 'vae_name', 'flux2-vae_small.safetensors'),
        },
        'latent_node': ('6', 'EmptyFlux2LatentImage'),
        'allowed_steps': (8, 16, 20),
        'default_steps': 16,
        'sizes': {'1:1': (512, 512), '16:9': (768, 432), '9:16': (432, 768)},
    },
    'qwen-image': {
        'profile': 'qwen-image',
        'display_name': 'Qwen-Image GGUF Q5',
        'workflow_file': 'workflow-api-qwen20steps.json',
        'workflow_version': 'qwen-image-gguf-q5-20step-v1',
        'model_id': 'qwen-image-Q5_K_M+Qwen2.5-VL-7B-Instruct-Q5_K_M+qwen_image_vae',
        # GGUF 量化：约 20GB 权重，24GB 显存可运行。
        'model_nodes': {
            '1': ('UnetLoaderGGUF', 'unet_name', 'qwen-image-Q5_K_M.gguf'),
            '2': ('CLIPLoaderGGUF', 'clip_name', 'Qwen2.5-VL-7B-Instruct-Q5_K_M.gguf'),
            '3': ('VAELoader', 'vae_name', 'qwen_image_vae.safetensors'),
        },
        'latent_node': ('6', 'EmptySD3LatentImage'),
        'allowed_steps': (20, 30),
        'default_steps': 20,
        'sizes': {'1:1': (1024, 1024), '16:9': (1344, 768), '9:16': (768, 1344)},
    },
}
DEFAULT_PROFILE = 'moss'


def current():
    """当前生效的模型档案；未知名称回退默认，避免配置笔误导致服务无法启动。"""
    name = os.environ.get('MOSS_MODEL_PROFILE', DEFAULT_PROFILE)
    return PROFILES.get(name, PROFILES[DEFAULT_PROFILE])


def get(name):
    return PROFILES.get(name)


def normalize_steps(value, profile=None):
    """把模板等来源的步数映射到当前档案允许的集合。"""
    profile = profile or current()
    if type(value) is int and value in profile['allowed_steps']:
        return value
    return profile['default_steps']


def public(profile=None):
    """对外暴露的模型能力，供前端渲染步数与画幅选项。"""
    profile = profile or current()
    return {
        'profile': profile['profile'],
        'display_name': profile['display_name'],
        'model_id': profile['model_id'],
        'workflow_version': profile['workflow_version'],
        'steps': list(profile['allowed_steps']),
        'default_steps': profile['default_steps'],
        'sizes': {ratio: list(size) for ratio, size in profile['sizes'].items()},
    }
