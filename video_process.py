@log_function_call(log_params=True, log_result=True)
def extract_keyframes(
    video_path: str,
    output_dir: str = "keyframes_output",
    min_scene_length: int = 15,
    sharpness_threshold: float = None,
    target_keyframes: int = 10,
    worker_num: int = 4
) -> List[dict]:
    """
    从视频中提取清晰的关键帧：
    - 使用 scenedetect 检测镜头边界；
    - 对每个有效镜头（长度 ≥ min_scene_length），提取其中最清晰的一帧；
    - 若镜头数量 > target_keyframes，则均匀采样 target_keyframes 个镜头；
    - 若镜头数量 ≤ target_keyframes，则每个镜头取一帧；
    - 自动估算清晰度阈值（基于拉普拉斯方差分布）；
    - 支持多线程并行处理以加速帧读取与清晰度计算。
    
    Args:
        video_path (str): 输入视频路径。
        output_dir (str): 关键帧保存目录。
        min_scene_length (int): 镜头最小帧数，低于此值的镜头被忽略。
        sharpness_threshold (float | None): 清晰度阈值，若为 None 则自动估算。
        target_keyframes (int): 目标关键帧数量上限。
        worker_num (int): 并行工作线程数。

    Returns:
        List[dict]: 每个元素包含 file_name, frame_idx, timestamp。
    """
    logger.info(f"🚀 启动关键帧提取，目标帧数: {target_keyframes}, 工作线程数: {worker_num}")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 获取视频 FPS 用于时间戳计算
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"❌ 无法打开视频: {video_path}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or total_frames <= 0:
        logger.error("❌ 无效的视频元数据")
        return []

    # 步骤1: 镜头检测
    try:
        video = open_video(video_path)
        scene_manager = SceneManager()
        detector = AdaptiveDetector(adaptive_threshold=12.0, min_content_val=8.0)
        scene_manager.add_detector(detector)
        scene_manager.detect_scenes(video=video)
        scene_list = scene_manager.get_scene_list()
        logger.info(f"✅ 检测到 {len(scene_list)} 个镜头")
    except Exception as e:
        logger.error(f"❌ 镜头检测失败: {e}")
        return []

    if not scene_list:
        logger.warning("⚠️ 未检测到任何镜头，跳过关键帧提取")
        return []

    # 过滤有效镜头（长度 ≥ min_scene_length）
    valid_scenes = [
        (start, end)
        for start, end in scene_list
        if (end.frame_num - start.frame_num) >= min_scene_length
    ]
    logger.info(f"🎯 有效镜头数量: {len(valid_scenes)}")

    if not valid_scenes:
        logger.warning("⚠️ 无满足最小长度的镜头")
        return []

    # 步骤2: 自动估算清晰度阈值（若未提供）
    if sharpness_threshold is None:
        logger.info("📊 自动估算清晰度阈值...")
        try:
            sharpness_threshold = estimate_sharpness_threshold_parallel(
                video_path, num_samples=50, worker_num=worker_num
            )
        except Exception as e:
            logger.error(f"⚠️ 清晰度估算失败，使用默认值 100.0: {e}")
            sharpness_threshold = 100.0

    # 步骤3: 决定选取哪些镜头
    if len(valid_scenes) > target_keyframes:
        # 均匀采样 target_keyframes 个镜头
        indices = np.linspace(0, len(valid_scenes) - 1, target_keyframes, dtype=int)
        selected_scenes = [valid_scenes[i] for i in indices]
        logger.info(f"🔍 从 {len(valid_scenes)} 个镜头中均匀采样 {len(selected_scenes)} 个")
    else:
        selected_scenes = valid_scenes
        logger.info(f"🔍 使用全部 {len(selected_scenes)} 个有效镜头")

    # 步骤4: 并行处理每个选中镜头，提取最清晰帧
    def process_single_scene(scene_data):
        start_time, end_time = scene_data
        start_frame = start_time.frame_num
        end_frame = end_time.frame_num

        best_idx, best_frame, best_score = -1, None, -1
        step = max(1, (end_frame - start_frame + 1) // 10)  # 每个镜头最多采10帧

        cap_local = cv2.VideoCapture(video_path)
        for idx in range(start_frame, end_frame + 1, step):
            cap_local.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap_local.read()
            if not ret or frame is None:
                continue
            _, score = is_sharp(frame, sharpness_threshold * 0.7)  # 容忍略低阈值
            if score > best_score:
                best_score, best_idx, best_frame = score, idx, frame
        cap_local.release()
        return (best_idx, best_frame, best_score)

    keyframe_candidates = []
    with ThreadPoolExecutor(max_workers=min(worker_num, len(selected_scenes))) as executor:
        futures = [executor.submit(process_single_scene, scene) for scene in selected_scenes]
        for future in as_completed(futures):
            try:
                idx, frame, score = future.result()
                if frame is not None and idx != -1:
                    keyframe_candidates.append((idx, frame))
            except Exception as e:
                logger.error(f"⚠️ 镜头处理出错: {e}")

    # 去重 & 排序
    seen = set()
    unique_keyframes = []
    for idx, frame in keyframe_candidates:
        if idx not in seen:
            seen.add(idx)
            unique_keyframes.append((idx, frame))
    unique_keyframes.sort(key=lambda x: x[0])

    # 最终截断至 target_keyframes（理论上不会超，但保险）
    final_keyframes = unique_keyframes[:target_keyframes]

    # 步骤5: 保存图像
    file_names_info = []
    for i, (frame_idx, frame) in enumerate(final_keyframes):
        filename = os.path.join(output_dir, f"keyframe_{i+1:03d}_frame{frame_idx}.jpg")
        timestamp = round(frame_idx / fps, 4)
        success = cv2.imwrite(filename, frame)
        if success:
            time_percent = frame_idx / total_frames if total_frames > 0 else 0
            logger.info(f"💾 保存关键帧: {filename} (帧 {frame_idx}, 时间 {timestamp}s, 位置 {time_percent:.2%})")
            file_names_info.append({
                "file_name": filename,
                "frame_idx": int(frame_idx),
                "timestamp": timestamp
            })
        else:
            logger.error(f"❌ 保存失败: {filename}")

    logger.info(f"🎉 成功提取 {len(file_names_info)} 个关键帧（每镜头最清晰帧）")
    return file_names_info
