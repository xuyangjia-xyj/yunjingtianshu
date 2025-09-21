import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 数据集配置
DATASET_CONFIG = {
    'train_dir': os.path.join(PROJECT_ROOT, 'data', 'train'),
    'val_dir': os.path.join(PROJECT_ROOT, 'data', 'val'),
    'test_dir': os.path.join(PROJECT_ROOT, 'data', 'test'),
    'class_indices_path': os.path.join(PROJECT_ROOT, 'data', 'class_indices.json'),
    'data_info_path': os.path.join(PROJECT_ROOT, 'data_inf_36.py'),
    'batch_size': 32,
    'num_workers': 4,
    'image_size': 224,
    'transforms': {
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }
}

# 模型配置
MODEL_CONFIG = {
    'model_name': 'mobilenet',
    'alpha': 1.0,  # MobileNet宽度乘数
    'class_num': 36,  # 类别数量
    'weights_dir': os.path.join(PROJECT_ROOT, 'weights'),
    'best_weight_path': os.path.join(PROJECT_ROOT, 'weights', 'best-epoch.pth'),
    'last_weight_path': os.path.join(PROJECT_ROOT, 'weights', 'last-epoch.pth'),
    'checkpoint_dir': os.path.join(PROJECT_ROOT, 'checkpoints'),
    'device': 'cuda' if os.path.exists('/dev/nvidia0') else 'cpu',  # 自动检测GPU
}

# 训练配置
TRAIN_CONFIG = {
    'epochs': 100,
    'learning_rate': 0.001,
    'lr_decay_epoch': 30,
    'lr_decay_gamma': 0.1,
    'weight_decay': 5e-4,
    'early_stopping_patience': 15,
    'log_interval': 10,
    'save_interval': 5,
    'output_dir': os.path.join(PROJECT_ROOT, 'runs'),
    'tensorboard_dir': os.path.join(PROJECT_ROOT, 'runs', 'tensorboard'),
}

# 测试配置
TEST_CONFIG = {
    'batch_size': 32,
    'result_dir': os.path.join(PROJECT_ROOT, 'results'),
    'output_csv_path': os.path.join(PROJECT_ROOT, 'output.csv'),
}

# UI配置
UI_CONFIG = {
    'window_title': '36类农作物识别系统',
    'window_size': (900, 650),
    'icon_path': os.path.join(PROJECT_ROOT, 'ui', 'icon.ico'),
    'font_path': os.path.join(PROJECT_ROOT, 'font', 'simhei.ttf'),
    'test_image_path': os.path.join(PROJECT_ROOT, 'test.png'),
    'image_display_size': (331, 241),
}

# 摄像头配置
CAMERA_CONFIG = {
    'camera_id': 0,
    'frame_width': 640,
    'frame_height': 480,
    'fps': 30,
    'save_dir': os.path.join(PROJECT_ROOT, 'captured_images'),
}

# 视频配置
VIDEO_CONFIG = {
    'save_dir': os.path.join(PROJECT_ROOT, 'processed_videos'),
    'output_format': 'avi',
    'fourcc': 'XVID',
}

# 日志配置
LOG_CONFIG = {
    'log_dir': os.path.join(PROJECT_ROOT, 'logs'),
    'log_file': os.path.join(PROJECT_ROOT, 'logs', 'app.log'),
    'log_level': 'INFO',
    'max_bytes': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
}

# Flask服务配置
FLASK_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'secret_key': 'your_secret_key_here',
    'upload_folder': os.path.join(PROJECT_ROOT, 'uploads'),
    'allowed_extensions': {'png', 'jpg', 'jpeg', 'gif'},
}

# API配置
API_CONFIG = {
    'timeout': 30,
    'max_file_size': 10 * 1024 * 1024,  # 10MB
    'response_format': 'json',  # json or xml
}

# 辅助功能配置
AUX_CONFIG = {
    'auto_create_dirs': True,  # 自动创建必要的目录
    'clear_cache_on_start': False,  # 启动时清除缓存
    'cache_dir': os.path.join(PROJECT_ROOT, '__pycache__'),
    'temp_dir': os.path.join(PROJECT_ROOT, 'temp'),
}


# 确保必要的目录存在
def ensure_directories():
    if AUX_CONFIG.get('auto_create_dirs', True):
        directories = [
            DATASET_CONFIG['train_dir'],
            DATASET_CONFIG['val_dir'],
            DATASET_CONFIG['test_dir'],
            MODEL_CONFIG['weights_dir'],
            MODEL_CONFIG['checkpoint_dir'],
            TRAIN_CONFIG['output_dir'],
            TRAIN_CONFIG['tensorboard_dir'],
            TEST_CONFIG['result_dir'],
            UI_CONFIG['save_dir'] if hasattr(UI_CONFIG, 'save_dir') else None,
            CAMERA_CONFIG['save_dir'],
            VIDEO_CONFIG['save_dir'],
            LOG_CONFIG['log_dir'],
            FLASK_CONFIG['upload_folder'],
            AUX_CONFIG['cache_dir'],
            AUX_CONFIG['temp_dir'],
        ]
        
        for dir_path in directories:
            if dir_path and not os.path.exists(dir_path):
                try:
                    os.makedirs(dir_path, exist_ok=True)
                except Exception as e:
                    print(f"警告: 无法创建目录 {dir_path}: {e}")


# 导出配置（便于其他模块导入）
CONFIG = {
    'project_root': PROJECT_ROOT,
    'dataset': DATASET_CONFIG,
    'model': MODEL_CONFIG,
    'train': TRAIN_CONFIG,
    'test': TEST_CONFIG,
    'ui': UI_CONFIG,
    'camera': CAMERA_CONFIG,
    'video': VIDEO_CONFIG,
    'log': LOG_CONFIG,
    'flask': FLASK_CONFIG,
    'api': API_CONFIG,
    'aux': AUX_CONFIG,
    'ensure_directories': ensure_directories
}


if __name__ == '__main__':
    # 测试配置加载
    print("配置加载测试:")
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据集目录: {DATASET_CONFIG['train_dir']}")
    print(f"模型类别数: {MODEL_CONFIG['class_num']}")
    print(f"UI窗口标题: {UI_CONFIG['window_title']}")
    print("\n配置项总数:")
    print(f"数据集配置: {len(DATASET_CONFIG)}项")
    print(f"模型配置: {len(MODEL_CONFIG)}项")
    print(f"训练配置: {len(TRAIN_CONFIG)}项")
    print(f"测试配置: {len(TEST_CONFIG)}项")
    print(f"UI配置: {len(UI_CONFIG)}项")
    
    # 测试目录创建
    print("\n测试目录创建...")
    ensure_directories()
    print("目录创建测试完成")