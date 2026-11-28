"""Frozen input-coordinate comparison. Predictor kind is the only arm difference."""

PROTOCOL_ID = 'input-coordinate-direct-20261122'
LAMBDA_UNTIED = 1e-5
PROMPT_COUNT = 16
MAX_PROMPT_LEN = 512
MAX_NEW_TOKENS = 32
SKIP_SOURCE = frozenset()
CATEGORY = 'creative_writing'
FIRST_SOURCE = frozenset((42, 56, 96, 112, 123, 135, 170, 175, 208, 236, 263, 266, 269, 318, 337, 358))
R3_SOURCE = frozenset((
    402, 421, 423, 430, 433, 489, 502, 535, 553, 577, 587, 600, 605, 619, 650, 662,
    670, 705, 759, 771, 783, 788, 797, 813, 815, 820, 864, 871, 885, 886, 888, 897,
    994, 995, 1025, 1098, 1133, 1143, 1187, 1193, 1216, 1227, 1236, 1254, 1309, 1310,
    1318, 1323, 1352, 1396, 1417, 1424, 1432, 1447, 1466, 1493, 1551, 1601, 1628, 1648,
    1649, 1651, 1738, 1762,
))
ALPHA = 0.1
BETA = 0.9
Q_LEVEL = 0.01
Q_VELOCITY = 0.0001
R_NOISE = 1.0
P0 = 1.0
KINDS = ('order0', 'difference', 'holt', 'kalman')

MODELS = (
    {'name': 'qwen3-4b', 'path': r'D:\models\Qwen3-4B', 'expect_tied': True},
    {'name': 'qwen3-8b', 'path': r'D:\models\Qwen3-8B', 'expect_tied': False},
)


def coordinate(kind, tied, alignment=None):
    """Shared numeric fields. Only `kind` changes across the four arms."""
    if kind not in KINDS:
        raise ValueError('unknown frozen predictor')
    body = {
        'kind': kind,
        'alpha': ALPHA,
        'beta': BETA,
        'q_level': Q_LEVEL,
        'q_velocity': Q_VELOCITY,
        'r': R_NOISE,
        'p0': P0,
        'tied': bool(tied),
    }
    if alignment is not None:
        body['alignment'] = alignment
        body['lambda'] = LAMBDA_UNTIED
    return body


def spec(kind, tied, alignment=None):
    return {
        'method': 'input_coordinate',
        'num_masks': 1,
        'impl': 'efficient',
        'tree': {'mode': 'static', 'branches': [2], 'pruning': False},
        'coordinate': coordinate(kind, tied, alignment),
    }


def eval_cfg():
    return {'max_new_tokens': MAX_NEW_TOKENS, 'temperature': 0.0, 'stop_on_eos': True, 'warmup': False}


def activate_replicate():
    """Disjoint longer run. Predictor numbers stay at the first-batch values."""
    global PROTOCOL_ID, PROMPT_COUNT, MAX_NEW_TOKENS, SKIP_SOURCE
    PROTOCOL_ID = 'input-coordinate-direct-20261122-r2'
    PROMPT_COUNT = 64
    MAX_NEW_TOKENS = 128
    SKIP_SOURCE = FIRST_SOURCE


def activate_aligned():
    """Same 64-prompt inventory as r2, after the prefix-alignment fix."""
    global PROTOCOL_ID, PROMPT_COUNT, MAX_NEW_TOKENS, SKIP_SOURCE
    PROTOCOL_ID = 'input-coordinate-direct-20261122-r3'
    PROMPT_COUNT = 64
    MAX_NEW_TOKENS = 128
    SKIP_SOURCE = FIRST_SOURCE


def activate_closed_qa():
    """Next category. Skip the creative-writing inventories already used."""
    global PROTOCOL_ID, PROMPT_COUNT, MAX_NEW_TOKENS, SKIP_SOURCE, CATEGORY
    PROTOCOL_ID = 'input-coordinate-direct-20261122-r4'
    PROMPT_COUNT = 64
    MAX_NEW_TOKENS = 128
    CATEGORY = 'closed_qa'
    SKIP_SOURCE = FIRST_SOURCE | R3_SOURCE


R4_SOURCE = frozenset((
    0, 4, 6, 11, 48, 55, 65, 66, 75, 84, 118, 119, 125, 128, 138, 156, 161, 168,
    171, 176, 179, 189, 200, 220, 221, 249, 256, 272, 274, 286, 288, 306, 310, 313,
    317, 325, 326, 327, 342, 344, 355, 377, 380, 383, 385, 393, 413, 415, 471, 486,
    514, 524, 573, 586, 590, 598, 602, 609, 618, 631, 636, 641, 643, 647,
))


def activate_category(category):
    """64 prompts from one unused Dolly category. Skip every inventory already run."""
    global PROTOCOL_ID, PROMPT_COUNT, MAX_NEW_TOKENS, SKIP_SOURCE, CATEGORY
    PROTOCOL_ID = 'input-coordinate-direct-20261122-r5'
    PROMPT_COUNT = 64
    MAX_NEW_TOKENS = 128
    CATEGORY = category
    SKIP_SOURCE = FIRST_SOURCE | R3_SOURCE | R4_SOURCE


R5_SOURCE = frozenset((
    1, 19, 26, 27, 62, 64, 78, 83, 86, 90, 91, 92, 101, 103, 111, 126, 129, 130,
    131, 136, 137, 139, 153, 163, 183, 184, 193, 194, 201, 205, 210, 252, 253, 262,
    265, 268, 273, 277, 297, 298, 301, 323, 334, 336, 340, 353, 363, 366, 368, 384,
    386, 388, 397, 405, 422, 429, 436, 453, 457, 461, 467, 476, 482, 493,
))


def activate_later(category, protocol_id):
    """After classification. Skip that inventory as well."""
    global PROTOCOL_ID, PROMPT_COUNT, MAX_NEW_TOKENS, SKIP_SOURCE, CATEGORY
    PROTOCOL_ID = protocol_id
    PROMPT_COUNT = 64
    MAX_NEW_TOKENS = 128
    CATEGORY = category
    SKIP_SOURCE = FIRST_SOURCE | R3_SOURCE | R4_SOURCE | R5_SOURCE
