import yaml

def main():
    path = '/home/pi/edge-rtsp-ai/config/local.yaml'
    with open(path, 'r') as f:
        data = yaml.safe_load(f)

    # Remove deprecated duplicate models from active_models
    data['active_models'] = [m for m in data.get('active_models', []) if m not in ('helmet', 'person_hailo_hq')]

    # Remove deprecated duplicate models from model_configs
    if 'model_configs' in data:
        data['model_configs'] = {k: v for k, v in data['model_configs'].items() if k not in ('helmet', 'person_hailo_hq')}

    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print("Successfully updated active_models on Pi:", data.get('active_models'))

if __name__ == '__main__':
    main()
