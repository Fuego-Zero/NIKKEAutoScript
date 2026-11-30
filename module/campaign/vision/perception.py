"""YOLO observations adapted to the prototype's existing image and map coordinates."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from module.campaign.vision.detection import detect_minimap, detect_scene
from module.campaign.vision.frame import frame_inputs
from module.campaign.vision.minimap import terrain
from module.campaign.vision.matching import ACCEPT_ROAD_IOU, MapMatcher


CHAPTER_40_MAP_SHA256 = '1d9d06b2786a9108940dff36ec3c96e09fc3dc69833653b8e197f2e50ce108fe'
CHAPTER_40_CORRIDOR_BOUNDS = (548., 642., 655., 704.)
CHAPTER_40_WEST_RAMP_WINDOWS = (
    ((25, 18, 181, 190), .74),
    ((39, 8, 156, 190), .79),
    ((48, 17, 172, 184), .78),
)


def crop_candidate(image, detection, margin=4):
    """裁出检测框周围的小图，并返回它在原图里的左上偏移。

    margin 给精定位留出余量，框本身可能把符号边缘切掉一两像素；裁剪范围被夹回图内，所以贴边的
    候选实际余量会小于 margin。返回的偏移必须加回精定位结果，否则坐标仍停留在局部图上。
    """
    box = np.asarray(detection.box)
    left, top = np.maximum(0, np.floor(box[:2] - margin)).astype(int)
    right, bottom = np.minimum(image.shape[1::-1], np.ceil(box[2:] + margin)).astype(int)
    return image[top:bottom, left:right], np.array([left, top])


@lru_cache(maxsize=1)
def arrow_template():
    """小队箭头的灰度模板，进程内只读一次。

    模板中心就是动画标定采用的箭头落点基准，换图等于改变标定，必须连带重新标定。
    """
    path = Path(__file__).parent / 'assets/squad_arrow_tpl.png'
    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(path)
    return template


def refine_arrow(image, candidate):
    """在 YOLO 候选框内做模板匹配，给出箭头的精确中心；不可信时返回 None。

    只在候选框内精定位，是为了保留动画标定使用的「模板中心」这一基准——整幅画面匹配会落在
    别的高亮处，等于悄悄换掉标定原点。
    箭头随呼吸动画变色变亮，所以用三组白/黄掩码分别匹配，取分数最高的一组；尺度要扫一遍是因为
    镜头缩放会让箭头大小变化。
    结果偏离候选中心超过 12 像素或框最大边的三分之一就丢弃（匹配到了相邻符号），
    最终分数低于 0.65 也返回 None，宁可这帧不定位也不要给出错误落点。
    """
    patch, offset = crop_candidate(image, candidate, margin=14)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    masks = [cv2.inRange(hsv, (0, 0, 215), (179, 110, 255)),
             cv2.inRange(hsv, (0, 0, 245), (179, 80, 255)),
             cv2.inRange(hsv, (5, 160, 190), (30, 255, 255))]
    best = None
    for scale in (.6, .65, .7, .75, .8, .85, .9, .95, 1., 1.05, 1.1, 1.15, 1.2):
        template = cv2.resize(arrow_template(), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if template.shape[0] > patch.shape[0] or template.shape[1] > patch.shape[1]:
            continue
        for mask in masks:
            scores = cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(scores)
            center = offset + point + np.array(template.shape[::-1]) / 2
            largest_side = np.max(np.ptp(np.reshape(candidate.box, (2, 2)), axis=0))
            if np.linalg.norm(center - candidate.center) > max(12., largest_side / 3):
                continue
            if best is None or score > best[0]:
                best = score, center
    return best[1] if best is not None and best[0] >= .65 else None


def squad_arrow(image):
    """客户区里小队箭头的精确中心；不是恰好一个可信箭头时返回 None。

    要求精定位后只剩一个结果：出现多个说明画面里有别的相似符号，这时无法确定哪个是小队，
    继续用会把移动指令发到错误位置。
    """
    candidates = [item for item in detect_scene(image, ('scene_squad_arrow',))]
    centers = [refine_arrow(image, item) for item in candidates]
    centers = [center for center in centers if center is not None]
    if len(centers) != 1:
        return None
    return centers[0]


def collectible_indicator(image):
    """画面里的收集品提示；没有则返回 None。

    提示同时出现多个时只取置信度最高的那个：它只用来判断「附近有收集品」，不需要全部列出。
    返回的 position 是检测框中心，没有做精定位，不能直接当点击落点用。
    """
    candidates = [item for item in detect_scene(image, ('scene_collectible_indicator',))]
    if not candidates:
        return None
    item = max(candidates, key=lambda candidate: candidate.confidence)
    return dict(kind='collectible_indicator', confidence=item.confidence,
                position=item.center.tolist(), detector='yolo', box=list(item.box))


def refine_ring(image, candidate):
    """在 YOLO 圆环框内拟合实际椭圆，返回圆心；证据不足时返回 None。

    圆环被透视压扁，所以拟合椭圆而不是圆。环是半透明的，会把下方道路的青色透上来（紧凑地图
    尤其明显），因此先取低饱和的白色，再把红色敌人标记连同膨胀一圈剔除，避免重叠时拟合被拽偏。
    虚线动画会让部分环段达不到白色阈值，所以用角度覆盖判断完整性：十六个角度扇区至少命中十一个，
    且 85% 分位的归一化半径偏差不超过 0.3，才认为拟合到的是整个环而不是一段弧。
    圆心必须落在候选框内，否则说明拟合跑到了相邻符号上。
    """
    patch, offset = crop_candidate(image, candidate)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Translucent rings inherit cyan from the road, especially in the compact map.
    white = cv2.inRange(hsv, (0, 0, 145), (179, 145, 255))
    red = cv2.inRange(hsv, (135, 45, 80), (179, 255, 255))
    white[cv2.dilate(red, np.ones((3, 3), np.uint8)) > 0] = 0
    ys, xs = np.nonzero(white)
    if len(xs) < 20:
        return None
    points = np.column_stack((xs, ys)).astype(np.float32)
    center, axes, angle = cv2.fitEllipse(points)
    axes = np.asarray(axes)
    if not np.isfinite([*center, *axes, angle]).all() or min(axes) < 6:
        return None
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
    normalized = (points - center) @ rotation.T / (axes / 2)
    angles = np.arctan2(normalized[:, 1], normalized[:, 0])
    coverage = len(np.unique(np.floor((angles + np.pi) * 8 / np.pi)))
    # The dashed animation can leave five of sixteen angular sectors below the white threshold.
    if coverage < 11 or np.quantile(np.abs(np.linalg.norm(normalized, axis=1) - 1), .85) > .3:
        return None
    center = np.asarray(center) + offset
    if np.any(center < candidate.box[:2]) or np.any(center > candidate.box[2:]):
        return None
    return center


def project_centers(points, matrix):
    """把面板像素坐标按单应投到地图坐标，结果保留一位小数。

    matrix 必须是有限的 3×3 单应。齐次分量接近 0 说明点投到了透视地平线上，这种结果没有意义，
    直接报错而不是返回一个巨大的坐标；空输入返回空列表，方便调用方不做特判。
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 3x3 map projection.')
    if not points:
        return []
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-8):
        raise ValueError('Marker projection reaches the perspective horizon.')
    projected = homogeneous[:, :2] / homogeneous[:, 2:]
    if not np.isfinite(projected).all():
        raise ValueError('Marker projection is not finite.')
    return projected.round(1).tolist()


def marker_candidates(image, mode):
    """小地图面板里可用的标记检测，已排掉贴边与界面控件上的误检。

    贴着面板边缘的框是被裁断的符号，中心会偏，一律丢弃。
    右下角是面板自带的图例、紧凑面板左上与右上是缩放与关闭控件，这些位置的「标记」都是界面元素；
    mode 必须来自本帧面板状态，只有缩略面板排除顶部两角控件。
    """
    height, width = image.shape[:2]
    result = []
    for item in detect_minimap(image, mode):
        left, top, right, bottom = item.box
        if left <= 3 or top <= 3 or right >= width - 3 or bottom >= height - 3:
            continue
        if item.center[0] >= width - 75 and item.center[1] >= height - 31:
            continue
        if mode == 'compact' and top < 29 and (left < 42 or right > width - 34):
            continue
        result.append(item)
    return result


def enemy_markers_overlap(first, second):
    """判断两个小地图检测框是否足以视为同一标记的竞争分类。

    框坐标均为当前面板像素；交集须覆盖较小框至少一半，才能阻止该标记参与导航。
    使用较小框面积而非 IoU，保留同一符号被不同类别检测为大小悬殊框时的冲突保护；
    仅边角相交的相邻普通敌人与 Boss 不互相屏蔽。无效或零面积框不构成竞争证据。
    本判据只判断框的几何重合，不按置信度选择敌人类别，也不合并跨帧敌人编号。
    """
    boxes = [np.asarray(item.box, float) for item in (first, second)]
    if any(box.shape != (4,) or not np.isfinite(box).all() for box in boxes):
        return False
    sizes = [box[2:] - box[:2] for box in boxes]
    if any(np.any(size <= 0) for size in sizes):
        return False
    intersection = np.minimum(boxes[0][2:], boxes[1][2:]) - np.maximum(boxes[0][:2], boxes[1][:2])
    if np.any(intersection <= 0):
        return False
    return bool(np.prod(intersection) >= .5 * min(np.prod(size) for size in sizes))


def enemy_marker_conflicts(candidates):
    """给同帧重叠的互斥敌人分类分配冲突编号，不合并相邻敌人的地图位置。

    输入框使用当前小地图面板像素；与普通／Boss 落点共用较小框至少半面积交叠的判据。
    仅普通、EX、Boss 之间的显著交叠属于冲突，相邻框的边角相交及小队圆环不参与冲突。
    返回候选下标到冲突编号的映射；编号仅在当前帧有效，不能用于跨帧敌人身份关联。
    """
    labels = {'minimap_enemy_normal', 'minimap_enemy_ex', 'minimap_enemy_boss'}
    roots = list(range(len(candidates)))
    conflicted = set()
    for index, item in enumerate(candidates):
        if item.label not in labels:
            continue
        for other_index in range(index):
            other = candidates[other_index]
            if other.label not in labels or item.label == other.label:
                continue
            if not enemy_markers_overlap(item, other):
                continue
            first, second = roots[index], roots[other_index]
            roots = [first if root == second else root for root in roots]
            conflicted.update((index, other_index))
    return {index: roots[index] for index in conflicted}


def detect_markers(image, matrix, mode):
    """小地图上的小队与敌人，按 matrix 投到地图坐标，返回（小队, 敌人）两组。

    小队必须通过圆环拟合，拟合失败就不计入——定位基准宁缺毋滥；敌人只取检测框中心，
    用于计数和粗略方位，精确落点另见 normal_enemy_markers。
    """
    candidates = marker_candidates(image, mode)
    players, enemies = [], []
    for item in candidates:
        if item.label == 'minimap_squad_ring':
            center = refine_ring(image, item)
            if center is not None:
                players.append(center)
        elif item.label in ('minimap_enemy_normal', 'minimap_enemy_ex', 'minimap_enemy_boss'):
            enemies.append(item.center)
    return project_centers(players, matrix), project_centers(enemies, matrix)


def chapter_40_corridor(position):
    """判断配准是否落在 40-6 结束后的南侧连接路段内，坐标为底图像素。"""
    x, y = position
    left, top, right, bottom = CHAPTER_40_CORRIDOR_BOUNDS
    return left <= x <= right and top <= y <= bottom


def chapter_40_west_ramp(position):
    """判断配准候选是否位于 40-20 后的西侧斜坡，坐标为底图像素。"""
    x, y = position
    return ((344. <= x <= 410. and 472. <= y <= 548.)
            or (337. <= x <= 377. and 548. < y <= 583.))


def review_chapter_40_south(matcher, panel, road, valid, player, full):
    """在第 40 章南侧弯道，用两个窗口复核紧凑地图的圆环配准。

    弯道外围与中央道路的重合度不同。全图粗搜须先消除远处歧义，两个局部窗口再分别对齐。
    保留主窗口的覆盖范围，外围未通过复核的道路和敌人不能用于规划。
    """
    if matcher.digest != CHAPTER_40_MAP_SHA256 or panel.shape[:2] != (211, 218):
        return full
    x, y = full['position']
    if 905. <= x <= 985. and 510. <= y <= 575.:
        # 参数边缘命中也可能选中同一平台上的另一透视解，导致短移前的展开实测相差数个路网格。
        if full['status'] == 'needs_review' or (full['road_iou'] < .74 and full['parameter_spread_px'] >= 22.):
            return review_chapter_40_platform(matcher, panel, road, valid, player, full, expanded=False)
        return full
    if full['status'] != 'needs_review' or full['search_scope'] != 'full':
        return full
    corridor = chapter_40_corridor((x, y))
    west_ramp = chapter_40_west_ramp((x, y))
    if west_ramp:
        iou_floor, margin_floor, spread_limit = .65, .11, 16.
    elif corridor:
        iou_floor, margin_floor, spread_limit = .64, .10, 13.
    elif 500. <= x <= 540. and 705. <= y <= 748.:
        iou_floor, margin_floor, spread_limit = .68, .13, 9.
    else:
        return full
    if (not iou_floor <= full['road_iou'] < ACCEPT_ROAD_IOU
            or full['coarse_margin'] < margin_floor or full['parameter_spread_px'] > spread_limit):
        return full
    return match_chapter_40_compact_windows(matcher, panel, road, valid, player, full['position'], full)


def match_chapter_40_compact_windows(matcher, panel, road, valid, player, anchor, fallback):
    """用南侧弯道的两份紧凑道路证据验证同帧小队附近的矩阵。"""
    probes = (player + [[0, 0], [-12, -12], [12, -12], [-12, 12], [12, 12]]).tolist()
    corridor = chapter_40_corridor(anchor)
    west_ramp = chapter_40_west_ramp(anchor)
    if west_ramp:
        windows = CHAPTER_40_WEST_RAMP_WINDOWS
    elif corridor:
        # 战后画面靠近平台，右侧弯道比画面左缘的平行道路提供更一致的几何证据。
        windows = (((31, 43, 215, 169), .73), ((54, 42, 194, 161), .75), ((58, 61, 215, 163), .78))
    else:
        windows = (((12, 34, 205, 130), .75), ((8, 18, 162, 151), .74), ((7, 17, 131, 148), .79))
    result = match_chapter_40_windows(matcher, panel, road, valid, player, anchor, fallback, windows, probes)
    if result is fallback:
        return fallback
    if west_ramp:
        key = 'chapter_40_west_ramp_registration'
    else:
        key = 'chapter_40_corridor_registration' if corridor else 'chapter_40_south_registration'
    result[key] = True
    return result


def match_chapter_40_windows(matcher, panel, road, valid, player, anchor, fallback, windows, probes):
    """在已收窄的底图坐标附近重配准两份道路，返回通过复核的当前帧矩阵。

    anchor 来自全局首选候选或本轮未经移动的小队位置。只在两份新配准的位置和透视一致时采用主窗口。
    """
    for index, (bounds, minimum) in enumerate(windows):
        left, top, right, bottom = bounds
        if any(not (left <= px < right and top <= py < bottom) for px, py in probes):
            if index == 0:
                return fallback
            continue
        window = np.s_[top:bottom, left:right]
        local_road, local_valid = np.zeros_like(road), np.zeros_like(valid)
        local_road[window], local_valid[window] = road[window], valid[window]
        try:
            if anchor is None:
                matcher.warm_parameters = matcher.warm_center = None
                matcher.local_steps = 0
            local = matcher.match_panel(panel, local_road, local_valid, player, expected_position=anchor)
            points = project_centers(probes, local['roi_to_map'])
        except (ValueError, cv2.error):
            if index == 0:
                return fallback
            continue
        if local['status'] != 'accepted' or local['road_iou'] < minimum:
            if index == 0:
                return fallback
            continue
        if index == 0:
            primary, coverage, primary_points = local, list(bounds), points
        elif np.max(np.linalg.norm(np.subtract(primary_points, points), axis=1)) <= 10.:
            result = dict(primary, coverage_bounds=coverage, coarse_margin=fallback['coarse_margin'])
            result.pop('anchor_error', None)
            return result
    return fallback


def review_chapter_40_viewport(matcher, image, known_squad, original):
    """十字扫描后的紧凑视野失配时，用当前圆环重新配准道路。

    仅处理同一南侧区域。圆环重新投影须与未移动的小队坐标一致，本次矩阵再用于投影视口中心，
    原小队坐标继续由调用方提供。
    """
    if matcher.digest != CHAPTER_40_MAP_SHA256 or original['status'] != 'needs_review':
        return original
    if (chapter_40_bridge_position(known_squad) or chapter_40_north_bend(known_squad)
            or chapter_40_north_platform_entry(known_squad) or chapter_40_north_ramp(known_squad)
            or chapter_40_exit_bend(known_squad)):
        return review_chapter_40_bridge_compact(matcher, image, known_squad, original)
    x, y = known_squad
    west_ramp = chapter_40_west_ramp(known_squad)
    if west_ramp:
        iou_floor, margin_floor, spread_limit = .63, .11, 16.
    elif chapter_40_corridor(known_squad):
        iou_floor, margin_floor, spread_limit = .63, .10, 13.
    elif 500. <= x <= 540. and 705. <= y <= 748.:
        iou_floor, margin_floor, spread_limit = .66, .12, 10.
    else:
        return original
    if (original['road_iou'] < iou_floor or original['coarse_margin'] < margin_floor
            or original['parameter_spread_px'] > spread_limit):
        return original
    if not west_ramp and np.linalg.norm(np.subtract(original['position'], known_squad)) > 34.:
        return original
    try:
        panel, road, valid, ring = minimap_masks(image)
        if west_ramp:
            projected_ring = project_centers([ring], original['roi_to_map'])[0]
            if not np.linalg.norm(np.subtract(projected_ring, known_squad)) <= 20.:
                return original
        result = match_chapter_40_compact_windows(matcher, panel, road, valid, ring, known_squad, original)
        if result is original or np.linalg.norm(np.subtract(result['position'], known_squad)) > 10.:
            # 逐帧复核另一个可靠种子，防止窄搜索区边界排除弯道切线上的正确位置。
            full = matcher.match_panel(panel, road, valid, ring)
            result = review_chapter_40_south(matcher, panel, road, valid, ring, full)
    except (ValueError, cv2.error):
        return original
    if result['status'] != 'accepted' or np.linalg.norm(np.subtract(result['position'], known_squad)) > 10.:
        return original
    return dict(result, chapter_40_ring_viewport=True)

def review_chapter_40_west_ramp_view(matcher, panel, road, valid, center, known_squad, original):
    """小队未移动时，用斜坡前方的两片道路验证当前视野，继续用调用方的小队位置。"""
    if (matcher.digest != CHAPTER_40_MAP_SHA256 or panel.shape[:2] != (211, 218)
            or original['status'] != 'needs_review' or original['search_scope'] != 'full'
            or not chapter_40_west_ramp(known_squad)):
        return original
    x, y = original['position']
    if (not 345. <= x <= 406. or not 520. <= y <= 630.
            or original['road_iou'] < .66 or original['coarse_margin'] < .11
            or original['parameter_spread_px'] > 12.):
        return original
    # 摄像头向主线脚圈平移后，圆环会消失。复核点覆盖可见敌人所在的视野下半部。
    probes = (center + [[0, 0], [-40, -35], [40, -35], [-40, 55], [40, 55]]).tolist()
    result = match_chapter_40_windows(matcher, panel, road, valid, center, original['position'],
                                      original, CHAPTER_40_WEST_RAMP_WINDOWS, probes)
    return original if result is original else dict(result, chapter_40_west_ramp_registration=True)


def review_chapter_40_expanded(matcher, panel, road, valid, player, full, exit_bend_seed=None):
    """在第 40 章南侧弯道复核展开面板的中央道路，供镜头和小队定位使用。

    先要求展开全图筛出明确位置，再用两个窗口核对位置与透视。只标记主窗口内的地图覆盖，
    避免把外围存在轮廓偏差的区域加入导航依据。
    """
    if (matcher.digest != CHAPTER_40_MAP_SHA256 or panel.shape[:2] != (462, 486)
            or full['status'] != 'needs_review' or full['search_scope'] != 'full'):
        return full
    x, y = full['position']
    if (985. <= x <= 1006. and 145. <= y <= 160.
            and 237. <= player[0] <= 262. and 264. <= player[1] <= 284.
            and .56 <= full['road_iou'] <= .608 and full['coarse_margin'] >= .065
            and 58. <= full['parameter_spread_px'] <= 100.):
        # 40-33 战后居中帧只能用于限定回正范围，下一帧须重新复核两片道路。
        return dict(full, chapter_40_exit_bend_seed=list(full['position']))
    if (exit_bend_seed is not None and 921. <= x <= 962. and 96. <= y <= 129.
            and 319. <= player[0] <= 353. and 263. <= player[1] <= 288.
            and .62 <= full['road_iou'] < ACCEPT_ROAD_IOU and full['coarse_margin'] >= .05
            and 50. <= full['parameter_spread_px'] <= 100.):
        windows = (((116, 206, 433, 421), .704), ((114, 210, 439, 420), .704),
                   ((102, 210, 436, 424), .706))
        probes = (player + [[0, 0], [-28, -24], [28, -24], [-28, 24], [28, 24]]).tolist()
        bend = match_chapter_40_windows(MapMatcher(matcher.package), panel, road, valid, player,
                                       exit_bend_seed, full, windows, probes)
        if bend is not full:
            return dict(bend, chapter_40_expanded_registration=True)
    if (895. <= x <= 988. and 471. <= y <= 575.) or (995. <= x <= 1138. and 510. <= y <= 568.):
        return review_chapter_40_platform(matcher, panel, road, valid, player, full, expanded=True)
    elevator_exit = 587. <= x <= 646. and 335. <= y <= 437.
    west_ramp = 350. <= x <= 414. and 441. <= y <= 539.
    west_junction = 338. <= x <= 368. and 539. < y <= 588.
    upper_elevator_exit = 892. <= x <= 970. and 306. <= y <= 403.
    probes = (player + [[0, 0], [-28, -24], [28, -24], [-28, 24], [28, 24]]).tolist()
    if (818. <= x <= 872. and 278. <= y <= 304. and np.array_equal(player, [243., 231.])
            and .685 <= full['road_iou'] < ACCEPT_ROAD_IOU and full['coarse_margin'] >= .19
            and full['parameter_spread_px'] <= 15.):
        # 向西展开侦察时，两块道路都包含上层平台及通往平台的连接道。
        windows = (((29, 68, 395, 302), .74), ((30, 75, 450, 312), .73))
        scout_probes = [*probes, [71., 120.], [370., 145.]]
        result = match_chapter_40_windows(MapMatcher(matcher.package), panel, road, valid, player,
                                          None, full, windows, scout_probes)
        if result is not full and np.linalg.norm(np.subtract(result['position'], full['position'])) <= 18.:
            return dict(result, chapter_40_expanded_registration=True)
    north_edge = chapter_40_north_edge(full['position']) and np.array_equal(player, [243., 231.])
    if .60 <= full['road_iou'] < ACCEPT_ROAD_IOU or north_edge:
        result = review_chapter_40_north_approach(matcher, panel, road, valid, player, full, probes)
        if result is not full:
            return result
    if (1024. <= x <= 1039. and 201. <= y <= 215.
            and 320. <= player[0] <= 352. and 255. <= player[1] <= 278.
            and .64 <= full['road_iou'] < ACCEPT_ROAD_IOU and full['coarse_margin'] >= .095
            and full['parameter_spread_px'] <= 35.):
        # 40-32 战后连接道的转角靠近窗口上沿，保留失败状态并让最后一次重试换取下移视野。
        return dict(full, chapter_40_north_ramp_reframe=True)
    if (chapter_40_bridge_landing(full['position']) and .59 <= full['road_iou'] < ACCEPT_ROAD_IOU
            and full['coarse_margin'] >= .125 and full['parameter_spread_px'] <= 14.):
        # 40-28B-1 战后小队来到分岔，复核圆环左侧的主路以及右侧的转角。
        landing_windows = (((255, 138, 381, 299), .85), ((240, 140, 375, 291), .85),
                           ((234, 155, 378, 297), .83))
        result = match_chapter_40_windows(matcher, panel, road, valid, player, full['position'],
                                          full, landing_windows, probes)
        if result is not full:
            return dict(result, chapter_40_expanded_registration=True)
    if (chapter_40_bridge_exit(full['position']) and .585 <= full['road_iou'] < ACCEPT_ROAD_IOU
            and full['coarse_margin'] >= .115 and full['parameter_spread_px'] <= 26.):
        # 40-28B-2 战后圆环向岔路口偏移，缩小右侧配准范围以排除相邻道路。
        exit_windows = (((249, 139, 378, 286), .86), ((240, 140, 375, 291), .86),
                        ((239, 145, 377, 293), .85))
        result = match_chapter_40_windows(matcher, panel, road, valid, player, full['position'],
                                          full, exit_windows, probes)
        if result is not full:
            return dict(result, chapter_40_expanded_registration=True)
    east_bridge = 1025. <= x <= 1074. and 360. <= y <= 423.
    if east_bridge:
        spread_limit = 34. if y >= 400. else 20.
    elif upper_elevator_exit:
        spread_limit = 22.
    else:
        spread_limit = 112. if west_junction else (48. if west_ramp else (30. if elevator_exit else 10.))
    if full['parameter_spread_px'] > spread_limit:
        return full
    alternate_windows = None
    if east_bridge:
        # 40-28 战后的桥头，圆环左上与右侧分岔须同时对齐。
        iou_floor, margin_floor = .60, .125
        if y >= 400.:
            windows = (((260, 160, 395, 302), .83), ((280, 160, 415, 303), .83))
        else:
            windows = (((260, 160, 395, 296), .89), ((280, 160, 415, 296), .84))
    elif upper_elevator_exit:
        # 40-25 电梯出口附近的上层道路和全图边缘形状不同，分别复核出口横路与左侧折角。
        iou_floor, margin_floor = .65, .19
        if player[0] < 252.:
            right = int(np.ceil(player[0])) + 31
            bottom = int(np.ceil(player[1])) + 29
            alternate_windows = (((60, 100, right, min(462, bottom)), .78),
                                 ((22, 80, right + 8, min(462, bottom + 6)), .76),
                                 ((92, 95, right, min(462, bottom + 4)), .77))
        if player[0] < 225.:
            windows, alternate_windows = alternate_windows, None
        elif player[0] < 252.:
            if 955. <= x and 228. <= player[0] and 263. <= player[1] <= 292.:
                # 战后小队处于横道入口，复核圆环前方的路面，给短移保留完整的近处落点。
                forward = int(np.ceil(player[0])) + 60
                bottom = int(np.ceil(player[1])) + 29
                windows = (((60, 100, forward, bottom), .74),
                           ((80, 90, forward + 1, bottom + 6), .735))
            else:
                windows = (((160, 180, 435, 329), .77), ((80, 100, 283, 322), .79),
                           ((60, 100, 298, 319), .77))
        elif 315. <= player[0]:
            right = min(486, int(player[0]) + 34)
            windows = (((60, 100, right, 322), .77),
                       ((180, 100, min(486, right + 6), 325), .77))
            if 342. <= player[0] <= 378. and 260. <= player[1] <= 299.:
                # 战后向横道右侧短移，需要在同一帧验证超过 40 底图像素的前方覆盖。
                alternate_windows = windows
                forward = int(np.ceil(player[0])) + 68
                windows = (((100, 100, forward, 320), .74), ((120, 105, forward - 3, 326), .74))
        else:
            windows = (((180, 180, 455, 326), .77), ((60, 100, 298, 319), .77),
                       ((160, 180, 435, 329), .77))
    elif west_ramp or west_junction:
        iou_floor, margin_floor = .63, .17 if west_junction else .15
        windows = (((115, 66, 339, 392), .735), ((147, 65, 363, 365), .72), ((146, 90, 328, 382), .765))
    elif elevator_exit:
        # 上层细长平台只用同一小队桥段的两份道路轮廓，避开与下层重合的面板边缘。
        iou_floor, margin_floor = .60, .16
        windows = (((119, 103, 311, 446), .75), ((117, 143, 370, 446), .73), ((104, 93, 339, 447), .74))
    elif 420. <= x <= 540. and 670. <= y <= 748.:
        iou_floor, margin_floor = .56, .15
        windows = (((72, 115, 302, 325), .80), ((74, 145, 320, 366), .81))
    elif 593. <= x <= 651. and 575. <= y <= 696.:
        iou_floor, margin_floor = .55, .11
        windows = (((149, 161, 463, 383), .79), ((154, 152, 414, 340), .79), ((175, 190, 478, 388), .83))
    elif 735. <= x <= 834. and 594. <= y <= 641.:
        iou_floor, margin_floor = .66, .13
        windows = (((101, 124, 454, 367), .86), ((136, 155, 430, 380), .90), ((75, 149, 412, 405), .88))
    else:
        return full
    if not iou_floor <= full['road_iou'] < ACCEPT_ROAD_IOU or full['coarse_margin'] < margin_floor:
        return full
    # 战后路口的粗搜尺度差异较大，两个窗口都须从全图独立找位，再核对与粗搜位置的距离。
    anchor = None if west_junction else full['position']
    result = match_chapter_40_windows(matcher, panel, road, valid, player, anchor, full, windows, probes)
    # 战后标记会改变道路遮罩。优先验证较宽的观测范围，其次复核当前圆环附近的轮廓。
    if result is full and alternate_windows is not None:
        result = match_chapter_40_windows(matcher, panel, road, valid, player, anchor,
                                          full, alternate_windows, probes)
    if west_junction and np.linalg.norm(np.subtract(result['position'], full['position'])) > 24.:
        return full
    ring_view_region = east_bridge or (upper_elevator_exit and 955. <= x)
    if result is full and ring_view_region and np.array_equal(player, [243., 231.]):
        return review_chapter_40_exit_ring_view(matcher, panel, player, full)
    return full if result is full else dict(result, chapter_40_expanded_registration=True)


def review_chapter_40_north_approach(matcher, panel, road, valid, player, full, probes):
    """复核第 40 章通往北侧平台的弯道。

    全图候选仍用于限定区域，两片道路各自从全图搜索。只有小队圆环及周围投影同时吻合才采用，
    覆盖限制在主窗口内，避免相邻层道路影响路线。
    """
    x, y = full['position']
    margin, spread = full['coarse_margin'], full['parameter_spread_px']
    deviation_limit = 40.
    local_margin, local_spread = .018, 22.
    post_battle = False
    if 1087. <= x <= 1097. and 366. <= y <= 379. and margin >= .125 and spread <= 66.:
        windows = (((247, 148, 386, 296), .85), ((234, 155, 378, 297), .85))
        in_region = chapter_40_north_approach
    elif 1080. <= x <= 1092. and 327. <= y <= 340. and margin >= .085 and spread <= 64.:
        if full['road_iou'] < .607:
            return full
        windows = (((234, 155, 378, 297), .835), ((247, 148, 386, 296), .825))
        in_region = chapter_40_north_bend
    elif 1030. <= x <= 1045. and 278. <= y <= 295. and margin >= .082 and spread <= 55.:
        if full['road_iou'] < .615:
            return full
        # 40-31 战后前侧路口与小队脚下的转角形状相似，复核更靠下的两片道路。
        windows = (((239, 167, 391, 318), .855), ((236, 161, 369, 291), .82))
        in_region = chapter_40_north_platform_entry
        deviation_limit = 45.
    elif (1023. <= x <= 1040. and 202. <= y <= 216. and .64 <= full['road_iou']
          and 314. <= player[0] <= 365. and 276. <= player[1] <= 295.
          and margin >= .08 and spread <= 24.):
        # 小队刚过 40-32 时，两个较宽窗口都要包含上层的转角和脚下连接道。
        post_battle = True
        windows = (((48, 170, 424, 366), .71), ((47, 174, 428, 361), .715),
                   ((44, 172, 424, 357), .71), ((64, 167, 445, 353), .72),
                   ((61, 172, 443, 359), .72), ((60, 172, 430, 367), .72),
                   ((53, 177, 438, 362), .715), ((50, 173, 427, 368), .715))
        deviation_limit = 27.
        local_margin, local_spread = .048, 30.

        def in_region(position):
            return 1043. <= position[0] <= 1055. and 205. <= position[1] <= 212.
    elif 1019. <= x <= 1035. and 194. <= y <= 208. and margin >= .095 and spread <= 24.:
        if full['road_iou'] < .64:
            return full
        # 爬上连接道后，保留两个窗口中较远的拐角，避免配准落在两条路之间。
        if player[0] > 340.:
            windows = (((56, 145, 445, 366), .717), ((52, 141, 445, 366), .71),
                       ((59, 150, 443, 372), .72))
        else:
            windows = (((40, 145, 429, 366), .705), ((35, 153, 429, 367), .70),
                       ((41, 149, 433, 375), .704))
        in_region = chapter_40_north_ramp
        deviation_limit = 27.
        local_margin, local_spread = .075, 30.
    elif (chapter_40_north_edge(full['position']) and np.array_equal(player, [243., 231.])
          and full['road_iou'] >= .85 and margin >= .08 and spread <= 16.):
        # 北侧边缘只有下方两段道路，额外核对两处敌人附近和右下连接道的投影。
        windows = (((4, 120, 426, 452), .88), ((14, 190, 447, 450), .89))
        in_region = chapter_40_north_edge
        local_margin, local_spread = .065, 20.
        deviation_limit = 12.
        probes = [*probes, [123., 410.], [191., 424.], [290., 435.]]
    else:
        return full
    fresh = MapMatcher(matcher.package)
    matches = []
    for index, (bounds, minimum) in enumerate(windows):
        left, top, right, bottom = bounds
        require_primary = not index and not post_battle
        if any(not (left <= px < right and top <= py < bottom) for px, py in probes):
            if require_primary:
                return full
            continue
        window = np.s_[top:bottom, left:right]
        local_road, local_valid = np.zeros_like(road), np.zeros_like(valid)
        local_road[window], local_valid[window] = road[window], valid[window]
        try:
            fresh.warm_parameters = fresh.warm_center = None
            fresh.local_steps = 0
            result = fresh.match_panel(panel, local_road, local_valid, player)
            points = project_centers(probes, result['roi_to_map'])
        except (ValueError, cv2.error):
            if require_primary:
                return full
            continue
        if (not in_region(result['position']) or result['road_iou'] < minimum
                or result['coarse_margin'] < local_margin or result['parameter_spread_px'] > local_spread):
            if require_primary:
                return full
            continue
        if (require_primary or post_battle) and np.linalg.norm(
                np.subtract(result['position'], full['position'])) > deviation_limit:
            if require_primary:
                return full
            continue
        for primary, primary_points, primary_bounds in matches:
            if np.max(np.linalg.norm(np.subtract(primary_points, points), axis=1)) > 8.:
                continue
            if post_battle and primary['position'][0] < 1046.:
                if result['position'][0] < 1046.:
                    continue
                primary, primary_bounds = result, bounds
            return dict(primary, status='accepted', coverage_bounds=list(primary_bounds),
                        coarse_margin=full['coarse_margin'], chapter_40_expanded_registration=True)
        if require_primary or post_battle:
            matches.append((result, points, bounds))
    return full


def review_chapter_40_exit_ring_view(matcher, panel, center, full):
    """侦察中心的全幅配准失配时，复用同帧圆环附近的道路证据定位视野。"""
    try:
        road, valid, ring = expanded_minimap_masks(panel)
        if np.linalg.norm(ring - center) <= 8.:
            return full
        fresh = MapMatcher(matcher.package)
        squad = fresh.match_panel(panel, road, valid, ring)
        squad = review_chapter_40_expanded(fresh, panel, road, valid, ring, squad)
        if squad['status'] != 'accepted':
            return full
        left, top, right, bottom = squad.get('coverage_bounds', (0, 0, 486, 462))
        if not (left <= center[0] < right and top <= center[1] < bottom):
            return full
        position = project_centers([center], squad['roi_to_map'])[0]
    except (ValueError, cv2.error):
        return full
    if not np.linalg.norm(np.subtract(position, full['position'])) <= 18.:
        return full
    return dict(squad, position=position, player_center=center.tolist(),
                chapter_40_expanded_registration=True, chapter_40_exit_ring_view=True)


def review_chapter_40_platform(matcher, panel, road, valid, player, full, *, expanded):
    """在 40-9 后平台上，分别全图配准两片保留转角的道路来消除相邻道路歧义。

    靠近平台时，整幅小地图的其他分区会影响候选位置。两片局部道路都必须独立搜索并通过门限，
    还须落在原候选附近。局部矩阵只用于本次回退和主窗口覆盖，不更新正常全图配准缓存。
    """
    eastern_view = expanded and full['position'][0] >= 995.
    if eastern_view:
        floor, margin = .65, .16
    else:
        floor, margin = (.61, .12) if expanded else (.66, .075)
    if (full['road_iou'] < floor or full['coarse_margin'] < margin
            or full['parameter_spread_px'] > 50.):
        return full
    if expanded:
        if eastern_view:
            windows = (((20, 195, 458, 350), .79), ((12, 181, 469, 361), .77), ((33, 201, 466, 414), .77))
        else:
            windows = (((20, 195, 458, 350), .79), ((61, 202, 466, 425), .79))
        dx, dy = 28, 24
    else:
        windows = (((7, 72, 211, 193), .87), ((22, 55, 205, 157), .86), ((30, 46, 203, 172), .82))
        dx, dy = 12, 12
    probes = (player + [[0, 0], [-dx, -dy], [dx, -dy], [-dx, dy], [dx, dy]]).tolist()
    fresh = MapMatcher(matcher.package)
    result = match_chapter_40_windows(fresh, panel, road, valid, player, None, full, windows, probes)
    if result is full or np.linalg.norm(np.subtract(result['position'], full['position'])) > 54.:
        return full
    key = 'chapter_40_expanded_registration' if expanded else 'chapter_40_platform_registration'
    return dict(result, **{key: True})


def expanded_minimap_masks(panel, require_player=True, locate_player=True):
    """提取生产展开面板的道路、有效域和实测小队圆环，供观测与导航共用。

    panel 必须是 1776×999 客户区内 486×462 的原始展开 ROI，不二次裁边或缩放。
    返回坐标均属于此 ROI；圆环需通过拟合，多个圆环或要求小队却未识别时抛 ValueError。
    侦察允许小队离屏，此时 player 为 None，调用方不得用视野中心套用小队坐标约束。
    locate_player=False 专供只定位视野的找敌人流程，不检测或校验小队圆环；此时须关闭 require_player。
    """
    if panel is None or panel.shape != (462, 486, 3):
        raise ValueError('展开地图定位需要 486×462 的原始画面裁图。')
    if require_player and not locate_player:
        raise ValueError('只定位视野时不能要求小队圆环。')
    players, _ = detect_markers(panel, np.eye(3), mode='expanded') if locate_player else ([], [])
    if len(players) > 1 or (require_player and len(players) != 1):
        raise ValueError(f'展开地图小队圆环数量无效：检测到 {len(players)} 个。')
    player = np.asarray(players[0], float) if players else None
    road = terrain(panel)
    valid = np.full(road.shape, 255, np.uint8)
    valid[:4] = valid[-4:] = 0
    valid[:, :4] = valid[:, -4:] = 0
    valid[-35:, -75:] = 0
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    icons = cv2.inRange(hsv, (0, 0, 180), (179, 95, 255))
    red = cv2.inRange(hsv, (0, 65, 160), (10, 255, 255))
    red |= cv2.inRange(hsv, (155, 65, 160), (179, 255, 255))
    valid[cv2.dilate(icons | red, np.ones((7, 7), np.uint8)) > 0] = 0
    if player is not None:
        cv2.circle(valid, tuple(np.rint(player).astype(int)), 34, 0, -1)
    road[valid == 0] = 0
    return road, valid, player


def chapter_40_bridge_position(position):
    """判断已确认的小队位置是否落在 40-28 后的东侧桥头。"""
    x, y = position
    return 1039. <= x <= 1077. and 375. <= y <= 420.


def chapter_40_bridge_landing(position):
    """40-28B-1 战后小队所在的桥头分岔。"""
    x, y = position
    return 1068. <= x <= 1080. and 401. <= y <= 419.


def chapter_40_bridge_exit(position):
    """40-28B-2 战后小队所在的桥头出口。"""
    x, y = position
    return 1080. < x <= 1088. and 398. <= y <= 410.


def chapter_40_north_approach(position):
    """40-30 战后弯道上的小队候选范围，采用章节底图坐标。"""
    x, y = position
    return 1057. <= x <= 1066. and 348. <= y <= 360.


def chapter_40_north_bend(position):
    """40-29 战后小队所在的北侧弯道出口，采用章节底图坐标。"""
    x, y = position
    return 1064. <= x <= 1074. and 323. <= y <= 335.


def chapter_40_north_platform_entry(position):
    """40-31 战后通往北侧平台的入口范围，采用章节底图坐标。"""
    x, y = position
    return 1057. <= x <= 1068. and 312. <= y <= 323.


def chapter_40_exit_bend(position):
    """40-33 战后北侧转角的小队范围，采用章节底图坐标。"""
    x, y = position
    return 995. <= x <= 1020. and 140. <= y <= 164.


def chapter_40_north_ramp(position):
    """第 40 章西侧平台下方连接道的小队位置，采用章节底图坐标。"""
    x, y = position
    return 1040. <= x <= 1055. and 200. <= y <= 214.


def chapter_40_north_edge(position):
    """第 40 章展开侦察到达北侧边缘时的视口中心，采用章节底图坐标。"""
    x, y = position
    return 1052. <= x <= 1077. and 40. <= y <= 63.


def review_chapter_40_bridge_compact(matcher, image, known_squad, original):
    """用当前圆环和未移动的小队坐标复核东侧紧凑地图中的相似道路。"""
    past_bend = chapter_40_north_bend(known_squad)
    platform_entry = chapter_40_north_platform_entry(known_squad)
    ramp = chapter_40_north_ramp(known_squad)
    exit_bend = chapter_40_exit_bend(known_squad)
    try:
        panel, road, valid, ring = minimap_masks(image)
        centered = 101. <= ring[0] <= 116. and 87. <= ring[1] <= 101.
        shifted_ramp = (ramp and known_squad[0] >= 1046.
                        and 116. < ring[0] <= 150. and 87. <= ring[1] <= 125.)
        near_center = (ramp and known_squad[0] >= 1046.
                       and 113. <= ring[0] <= 122. and 99. <= ring[1] <= 105.)
        if (past_bend or platform_entry or ramp) and not (centered or shifted_ramp or near_center):
            return original
        if exit_bend:
            if not (101. <= ring[0] <= 118. and 91. <= ring[1] <= 106.):
                return original
            # 复核 40-33 战后脚下横向转角，避开下方会混入相似道路的区域。
            windows = (((40, 78, 143, 119), .727), ((35, 78, 143, 124), .71),
                       ((37, 77, 142, 122), .705), ((41, 75, 146, 122), .71))
        elif near_center:
            windows = (((82, 73, 174, 155), .72), ((79, 76, 177, 159), .71),
                       ((74, 73, 178, 159), .71))
        elif shifted_ramp and ring[1] > 101.:
            # 镜头继续向北时，圆环和下方弯道一起移到视口右下。
            windows = (((88, 79, 183, 161), .725), ((95, 80, 178, 153), .735),
                       ((97, 80, 185, 158), .72))
            if ring[0] > 138. or ring[1] > 113.:
                dx, dy = map(int, np.rint(np.maximum(ring - [130., 108.], 0.)))
                windows = tuple(((left + dx, top + dy, right + dx, bottom + dy), score)
                                for (left, top, right, bottom), score in windows)
        elif shifted_ramp:
            # 主线镜头向北侧敌人平移时，保留右移圆环周围的两片连续道路。
            windows = (((85, 68, 180, 150), .735), ((88, 68, 178, 141), .735),
                       ((94, 69, 182, 147), .735))
        elif ramp:
            # 坡道上方的平路和右下弯道处于不同深度，复核实测圆环附近。
            windows = (((75, 73, 174, 155), .71), ((68, 68, 172, 154), .708),
                       ((71, 74, 143, 142), .719))
        elif platform_entry:
            # 靠近平台前的紧凑视野保留圆环右下侧连接道。
            windows = (((75, 49, 165, 153), .80), ((61, 51, 161, 149), .79),
                       ((55, 50, 155, 143), .79))
        elif past_bend:
            # 北侧出口视野左上是连接路，右侧包含相似平行路，限制配准范围。
            windows = (((52, 44, 147, 129), .765), ((57, 42, 152, 131), .745),
                       ((65, 38, 158, 136), .735))
        else:
            windows = (((90, 40, 200, 111), .84), ((80, 50, 150, 140), .83),
                       ((80, 50, 210, 120), .83))
        probes = (ring + [[0, 0], [-12, -12], [12, -12], [-12, 12], [12, 12]]).tolist()
        result = match_chapter_40_windows(matcher, panel, road, valid, ring, known_squad,
                                          original, windows, probes)
    except (ValueError, cv2.error):
        return original
    distance_limit = 9. if past_bend or platform_entry else 12.
    if result is original or not np.linalg.norm(np.subtract(result['position'], known_squad)) <= distance_limit:
        return original
    return dict(result, chapter_40_ring_viewport=True)


def review_chapter_40_ramp_neighborhood(matcher, panel, road, valid, player, expected_position):
    """复核横移后照到完整拐角的连接道，限制在未移动的小队附近。"""
    horizontal = 315. <= player[0] <= 353. and 251. <= player[1] <= 278.
    reframed = (1046. <= expected_position[0] and 314. <= player[0] <= 365.
                and 276. <= player[1] <= 295.)
    if not (horizontal or reframed):
        return None
    fresh = MapMatcher(matcher.package)
    full = fresh.match_panel(panel, road, valid, player)
    result = review_chapter_40_expanded(fresh, panel, road, valid, player, full)
    if result['status'] != 'accepted' or not result.get('chapter_40_expanded_registration'):
        return None
    left, top, right, bottom = result['coverage_bounds']
    distance = float(np.linalg.norm(np.subtract(result['position'], expected_position)))
    if not (left <= 243 < right and top <= 231 < bottom and distance <= 10.):
        return None
    return dict(result, anchor_error=distance, neighborhood_cross_checked=True)


def match_chapter_40_bridge_neighborhood(matcher, panel, road, valid, player, expected_position):
    """只凭未移动的小队坐标与同帧两片道路复核东侧桥头附近的视野。"""
    if matcher.digest != CHAPTER_40_MAP_SHA256:
        return None
    if chapter_40_exit_bend(expected_position):
        fresh = MapMatcher(matcher.package)
        full = fresh.match_panel(panel, road, valid, player)
        result = review_chapter_40_expanded(fresh, panel, road, valid, player, full,
                                           exit_bend_seed=expected_position)
        bounds = result.get('coverage_bounds')
        distance = float(np.linalg.norm(np.subtract(result['position'], expected_position)))
        if (result['status'] == 'accepted' and result.get('chapter_40_expanded_registration')
                and bounds is not None and bounds[0] <= 243 < bounds[2] and bounds[1] <= 231 < bounds[3]
                and distance <= 10.):
            return dict(result, anchor_error=distance, neighborhood_cross_checked=True)
        return None
    if chapter_40_north_ramp(expected_position):
        return review_chapter_40_ramp_neighborhood(matcher, panel, road, valid, player, expected_position)
    at_exit = chapter_40_bridge_exit(expected_position)
    north_approach = chapter_40_north_approach(expected_position)
    past_bend = chapter_40_north_bend(expected_position)
    platform_entry = chapter_40_north_platform_entry(expected_position)
    north = north_approach or past_bend or platform_entry
    if not (chapter_40_bridge_position(expected_position) or at_exit or north):
        return None
    center_x, center_y = map(int, np.rint(player))
    height, width = panel.shape[:2]
    # 朝桥头目标平移时，圆环下移且上面同时出现另一层路面，窄窗之间仍可互证。
    shifted_view = 223 <= center_x <= 260 and 269 <= center_y <= 283
    landing_view = ((chapter_40_bridge_landing(expected_position) or at_exit)
                    and 238 <= center_x <= 254 and 252 <= center_y <= 267)
    exit_pan = at_exit and 248 <= center_x <= 272 and 326 <= center_y <= 346
    long_exit_pan = at_exit and 242 <= center_x <= 271 and 380 <= center_y <= 404
    north_view = north and 237 <= center_x <= 254 and 245 <= center_y <= 262
    north_pan = north_approach and 222 <= center_x <= 243 and 297 <= center_y <= 324
    bend_pan = (past_bend or platform_entry) and 242 <= center_x <= 265 and 264 <= center_y <= 290
    if (at_exit and not (landing_view or exit_pan or long_exit_pan)
            or north and not (north_view or north_pan or bend_pan)):
        return None
    if bend_pan:
        # 出弯向左上平移时，复核同帧圆环及面板中心的连接道路。
        windows = (((167, 207, 320, 337), .92), ((178, 195, 320, 337), .905),
                   ((173, 203, 318, 355), .895))
    elif north_pan:
        # 北向平移后，圆环与前方路口必须同时落在复核覆盖内。
        windows = (((147, 211, 289, 352), .91), ((136, 209, 292, 351), .90))
    elif north_view and platform_entry:
        # 出口旁的连接道出现在画面更下方，两处配准都保留这段连续道路。
        windows = (((164, 173, 309, 325), .87), ((170, 165, 314, 313), .867),
                   ((156, 169, 313, 321), .86))
    elif north_view and past_bend:
        # 弯道出口在展开首屏中与前一位置的道路轮廓不同，复核圆环两侧。
        windows = (((158, 166, 305, 312), .857), ((146, 159, 306, 309), .84),
                   ((162, 155, 303, 296), .843))
    elif north_view:
        # 弯道收图后重开，圆环靠近视口中心，优先复核其左上连接路段。
        windows = (((162, 155, 303, 296), .87), ((151, 153, 307, 295), .855),
                   ((166, 150, 306, 296), .86))
    elif long_exit_pan:
        # 向北拖动更远时，仍须把面板中心和圆环保留在两个道路窗口内。
        windows = (((180, 217, 300, 429), .90), ((164, 212, 302, 434), .89),
                   ((180, 210, 324, 439), .887))
    elif exit_pan:
        # 平移朝下一个敌人时，面板中心与圆环之间的路段也须落在两处复核覆盖内。
        windows = (((181, 215, 314, 371), .92), ((179, 207, 315, 374), .91))
    else:
        if landing_view:
            # 40-28B-1 战后桥头回中，圆环左上方的横路和右侧转角均在当前画面中。
            spans = ((74, 115, 57, 32, .88), (79, 125, 54, 31, .875))
        elif shifted_view:
            spans = ((46, 102, 89, 34, .75), (52, 112, 90, 35, .75))
        else:
            spans = ((46, 102, 89, 34, .85), (52, 112, 90, 35, .85), (50, 110, 75, 36, .87))
        windows = []
        for left_span, top_span, right_span, bottom_span, minimum in spans:
            bounds = (max(4, center_x - left_span), max(4, center_y - top_span),
                      min(width - 4, center_x + right_span), min(height - 4, center_y + bottom_span))
            left, top, right, bottom = bounds
            if left <= 243 < right and top <= 231 < bottom:
                windows.append((bounds, minimum))
    if len(windows) < 2:
        return None
    fallback = {'coarse_margin': 0.}
    probes = (player + [[0, 0], [-28, -24], [28, -24], [-28, 24], [28, 24]]).tolist()
    if exit_pan or long_exit_pan or north_view or north_pan or bend_pan:
        probes.append([243., 231.])
    result = match_chapter_40_windows(matcher, panel, road, valid, player, expected_position,
                                      fallback, windows, probes)
    if result is fallback:
        return None
    distance = float(np.linalg.norm(np.subtract(result['position'], expected_position)))
    if not distance <= (12. if shifted_view or exit_pan or long_exit_pan else 10.):
        return None
    return dict(result, anchor_error=distance, neighborhood_cross_checked=True)


def match_squad_neighborhood(matcher, panel, expected_position, *, tight=False, window=None):
    """将低重合度的展开图限制在新测小队圆环附近重配准，返回该范围内的证据。

    expected_position 必须是本次观测的可靠位置候选或已确认位置。范围按原始展开 ROI 的像素给出，
    变换仍使用完整面板坐标系。小队坐标约束与道路匹配均须通过，圈外的道路和敌人不属于本次证据。
    """
    try:
        road, valid, player = expanded_minimap_masks(panel)
        if not tight and window is None:
            bridge = match_chapter_40_bridge_neighborhood(matcher, panel, road, valid, player, expected_position)
            if bridge is not None:
                return bridge
        center_x, center_y = map(int, np.rint(player))
        height, width = panel.shape[:2]
        if window is None:
            window = (85, 85, 105, 65) if tight else (125, 125, 115, 115)
        west, east, up, down = window
        left, top = max(4, center_x - west), max(4, center_y - up)
        right, bottom = min(width - 4, center_x + east), min(height - 4, center_y + down)
        local_road, local_valid = np.zeros_like(road), np.zeros_like(valid)
        area = np.s_[top:bottom, left:right]
        local_road[area], local_valid[area] = road[area], valid[area]
        result = matcher.match_panel(panel, local_road, local_valid, player, expected_position=expected_position)
    except (ValueError, cv2.error):
        return None
    if result['status'] != 'accepted' or result['road_iou'] < .85:
        return None
    return dict(result, coverage_bounds=[left, top, right, bottom])


def normal_enemy_markers(image, matrix, mode):
    """普通敌人标记的精确位置，已排除 EX 弹窗带出的误检。

    EX 关卡弹窗可带普通敌人样式标记；与 EX 或 Boss 显著重合的普通候选丢弃，相邻框不互相屏蔽。
    落点取红色像素凸包的重心而不是检测框中心：标记是水滴形，框中心会偏向尖端，
    重心更贴近它在地图上的实际位置。红色跨越色相环两端，要分两段取。
    """
    candidates = marker_candidates(image, mode)
    normals = [item for item in candidates if item.label == 'minimap_enemy_normal']
    excluded = [item for item in candidates if item.label in ('minimap_enemy_ex', 'minimap_enemy_boss')]
    centers = []
    for item in normals:
        if any(enemy_markers_overlap(item, other) for other in excluded):
            continue
        patch, offset = crop_candidate(image, item, margin=0)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (135, 45, 80), (179, 255, 255))
        red |= cv2.inRange(hsv, (0, 60, 140), (8, 255, 255))
        ys, xs = np.nonzero(red)
        if len(xs) < 6:
            continue
        moments = cv2.moments(cv2.convexHull(np.column_stack((xs, ys)).astype(np.float32)))
        if moments['m00'] <= 0:
            continue
        centers.append(offset + [moments['m10'] / moments['m00'], moments['m01'] / moments['m00']])
    return project_centers(centers, matrix)


def boss_enemy_markers(image, matrix, mode):
    """将完整、无跨类重叠的 Boss 标记框中心投到底图，不用普通三角的红色重心定位骷髅图标。

    输入为当前裁好的紧凑或展开面板；坐标仅供同类型目标导航，不推断主线身份。
    与普通或 EX 显著重合的 Boss 宁可忽略；仅边角相交的独立标记保留，不把竞争类别交给移动闭环。
    """
    candidates = marker_candidates(image, mode)
    bosses = [item for item in candidates if item.label == 'minimap_enemy_boss']
    others = [item for item in candidates if item.label in ('minimap_enemy_normal', 'minimap_enemy_ex')]
    centers = []
    for item in bosses:
        overlap = any(enemy_markers_overlap(item, other) for other in others)
        if not overlap:
            centers.append(item.center)
    return project_centers(centers, matrix)


def minimap_masks(image):
    """紧凑小地图的面板、道路掩码、有效域与小队圆心，供底图配准使用。

    小队完全由 YOLO 加圆环拟合给出，同时沿用原有的紧凑道路停止判据；圆环不是恰好一个就报错，
    定位基准不允许歧义。
    面板要先把客户区缩放到 1920×1080 再裁，固定 ROI 是按该尺寸标定的。
    有效域排掉边框和三处界面控件；非道路色的高亮区域会被膨胀后剔除，但剔除前先在
    亮度图上把圆环周围挖掉，否则环自身的白色会连带把身边的道路一起排掉。
    最后再把圆环本体从有效域里扣掉，并要求剩余道路至少 200 像素，低于此量配准必然不可靠。
    """
    if image.shape != (999, 1776, 3):
        raise ValueError('Expected a 1776x999 client frame for compact-map observation.')
    panel = frame_inputs(image).compact
    players, _ = detect_markers(panel, np.eye(3), mode='compact')
    if len(players) != 1:
        raise ValueError(f'Expected one compact-map squad ring, got {len(players)}.')
    player = np.asarray(players[0])
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (85, 65, 115), (115, 255, 255))
    road = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    valid = np.full(road.shape, 255, np.uint8)
    valid[:3] = valid[-3:] = 0
    valid[:, :3] = valid[:, -3:] = 0
    valid[:29, :42] = valid[:29, -34:] = valid[-31:, -76:] = 0
    # 高亮青蓝网格仍属于道路色域，不能膨胀成图标遮罩而抹掉周围道路。
    bright = ((hsv[:, :, 2] > 225) & (blue == 0)).astype(np.uint8) * 255
    cv2.circle(bright, tuple(np.rint(player).astype(int)), 29, 0, -1)
    valid[cv2.dilate(bright, np.ones((15, 15), np.uint8)) > 0] = 0
    cv2.circle(valid, tuple(np.rint(player).astype(int)), 21, 0, -1)
    road[valid == 0] = 0
    if np.count_nonzero(road) < 200:
        raise ValueError('Too little minimap road evidence.')
    return panel, road, valid, player


def compact_road_masks(image):
    """紧凑小地图的道路与有效域，不要求小队圆环；供视野中心定位使用。

    提取规则与 minimap_masks 一致，只去掉圆环周边的遮罩；圆环存在时靠非道路色的亮度
    过滤吸收。青蓝色道路及其高亮网格不得加入图标遮罩，防止膨胀后丢失主要道路证据。
    """
    if image.shape != (999, 1776, 3):
        raise ValueError('Expected a 1776x999 client frame for compact-map observation.')
    panel = frame_inputs(image).compact
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (85, 65, 115), (115, 255, 255))
    road = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    valid = np.full(road.shape, 255, np.uint8)
    valid[:3] = valid[-3:] = 0
    valid[:, :3] = valid[:, -3:] = 0
    valid[:29, :42] = valid[:29, -34:] = valid[-31:, -76:] = 0
    # 高亮青蓝网格仍属于道路色域，不能膨胀成图标遮罩而抹掉周围道路。
    bright = ((hsv[:, :, 2] > 225) & (blue == 0)).astype(np.uint8) * 255
    valid[cv2.dilate(bright, np.ones((15, 15), np.uint8)) > 0] = 0
    road[valid == 0] = 0
    if np.count_nonzero(road) < 200:
        raise ValueError('Too little minimap road evidence.')
    return panel, road, valid
