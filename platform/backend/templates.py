"""内置宣传配图模板。模板只提供默认值，用户仍可编辑全部参数。"""

TEMPLATES = (
    {
        'id': 'event-background',
        'version': 1,
        'name': '活动背景',
        'description': '适合活动主视觉与横幅，横向画幅，留出标题空间。',
        'prompt': '柔和的渐变光晕背景，抽象几何层次，留白充足，适合活动主视觉，高清质感',
        'negative_prompt': '文字、水印、logo、人物、杂乱细节',
        'steps': 8,
        'aspect_ratio': '16:9',
    },
    {
        'id': 'social-illustration',
        'version': 1,
        'name': '社交媒体插画',
        'description': '方形配图，适合社媒动态，主体明确、色彩明快。',
        'prompt': '简洁的扁平插画，明快配色，单一主体，干净背景，社媒配图风格',
        'negative_prompt': '文字、水印、logo、复杂背景',
        'steps': 8,
        'aspect_ratio': '1:1',
    },
    {
        'id': 'article-cover',
        'version': 1,
        'name': '文章封面背景',
        'description': '横向封面背景，氛围感强，便于叠加标题。',
        'prompt': '有氛围感的编辑插画背景，柔和光影，层次深远，画面一侧留白，适合文章封面',
        'negative_prompt': '文字、水印、logo、密集人群',
        'steps': 16,
        'aspect_ratio': '16:9',
    },
)

BY_ID = {item['id']: item for item in TEMPLATES}
FEEDBACK_CATEGORIES = ('off_topic', 'composition', 'artifact', 'other', 'none')


def get(template_id):
    return BY_ID.get(template_id)


def public():
    return [dict(item) for item in TEMPLATES]
