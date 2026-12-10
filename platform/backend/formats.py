"""Small, hardware-bounded, exact aspect ratios; all sides divisible by 16.

画幅来自当前模型档案（models.py），默认 MOSS-Image 为 512/768 级，
切换到 Qwen-Image 后为 1024 级。
"""
from .models import current

ASPECT_SIZES = current()['sizes']
SIZE_ASPECTS = {size: ratio for ratio, size in ASPECT_SIZES.items()}
DEFAULT_SIZE = next(iter(ASPECT_SIZES.values()))


def job_dimensions(job):
    width, height = job.get('width', DEFAULT_SIZE[0]), job.get('height', DEFAULT_SIZE[1])
    if type(width) is not int or type(height) is not int or (width, height) not in SIZE_ASPECTS:
        raise ValueError('Unapproved image dimensions')
    return width, height
