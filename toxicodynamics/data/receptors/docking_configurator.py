import re
import os

def update_config_file(input_config_path, output_config_path, protein_name, box_dimensions, box_center):
    # Чтение исходного конфигурационного файла
    with open(input_config_path, 'r') as file:
        config_content = file.read()

    # Замена названия белка в конфигурационном файле
    config_content = re.sub(r'receptor\s*=\s*.*\.pdbqt', f'receptor = ./data_and_config/receptors/{protein_name}_clean.pdbqt', config_content)

    # Замена значений box dimensions и box center
    config_content = re.sub(r'center_x\s*=\s*-?\d+\.\d+', f'center_x = {box_center[0]}', config_content)
    config_content = re.sub(r'center_y\s*=\s*-?\d+\.\d+', f'center_y = {box_center[1]}', config_content)
    config_content = re.sub(r'center_z\s*=\s*-?\d+\.\d+', f'center_z = {box_center[2]}', config_content)
    config_content = re.sub(r'size_x\s*=\s*-?\d+\.\d+', f'size_x = {box_dimensions[0]}', config_content)
    config_content = re.sub(r'size_y\s*=\s*-?\d+\.\d+', f'size_y = {box_dimensions[1]}', config_content)
    config_content = re.sub(r'size_z\s*=\s*-?\d+\.\d+', f'size_z = {box_dimensions[2]}', config_content)

    # Обновление output_directory и log-файла
    results_dir = os.path.join("..", "results", protein_name)  # Папка для результатов докинга
    config_content = re.sub(r'output_directory\s*=\s*.*', f'output_directory = ./results/{protein_name}', config_content)
    config_content = re.sub(r'log\s*=\s*.*', f'log = ./results/{protein_name}/log.txt', config_content)

    # Сохранение нового конфигурационного файла
    with open(output_config_path, 'w') as file:
        file.write(config_content)

def process_message(message, input_config_path):
    # Извлечение данных из сообщения
    protein_name_match = re.search(r'(\w+)\n', message)
    box_dimensions_match = re.search(r'Box dimensions \(([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+)\)', message)
    box_center_match = re.search(r'Box center \(([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+),\s*([-+]?\d+\.\d+)\)', message)

    if not protein_name_match or not box_dimensions_match or not box_center_match:
        raise ValueError("Не удалось извлечь данные из сообщения")

    protein_name = protein_name_match.group(1)
    box_dimensions = (box_dimensions_match.group(1), box_dimensions_match.group(2), box_dimensions_match.group(3))
    box_center = (box_center_match.group(1), box_center_match.group(2), box_center_match.group(3))

    # Создание папки для результатов докинга, если она не существует
    results_dir = os.path.join("..", "results", protein_name)
    os.makedirs(results_dir, exist_ok=True)

    # Создание пути для нового конфигурационного файла (в текущей папке)
    output_config_path = f"{protein_name}_config.txt"

    # Обновление конфигурационного файла
    update_config_file(input_config_path, output_config_path, protein_name, box_dimensions, box_center)

    print(f"Новый конфигурационный файл сохранен: {output_config_path}")
    print(f"Папка для результатов докинга создана: {results_dir}")

# Пример использования
message = """7xnk
Box dimensions (31.90, 24.34, 24.09)
Box center (129.38, 105.93, 100.80)"""

input_config_path = "./8ef6_config.txt"  # Путь к исходному конфигурационному файлу

process_message(message, input_config_path)
