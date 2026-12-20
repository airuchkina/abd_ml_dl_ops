# abd_ml_dl_ops

Обучение модели предсказания цены аренды жилья в Лондоне. Данные загружаются
из Yandex Object Storage, обученная модель сохраняется в Docker volume.


## Задача

По признакам объявления (район, тип жилья, число комнат и спальных мест,
координаты, минимальный срок аренды) предсказать цену аренды за ночь.

## Cборка образа и запуск обучения модели

В .env добавье значения:

```
AWS_ACCESS_KEY_ID=...  
AWS_SECRET_ACCESS_KEY=...
```

Выполните команду 
```
docker compose up --build 
```

Cервис `train` загружает подготовленные данные из
S3-хранилища, обучает модель и сохраняет её в `model.pkl` в общий volume. Сервис `api`  загружает готовую модель из того же volume и
предсказывает цену по признакам объявления через метод `POST /predict`

## Тeстирование (пример для 1 части)
```
curl http://localhost:8000/health
```
Ожидаемый ответ
```
{"status":"ok"}
```
Проверить конкретный вариант (из df.loc[[92]])
```
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "latitude": 51.517917,
  "longitude": -0.074618,
  "accommodates": 5,
  "bathrooms": 1.0,
  "bedrooms": 1.0,
  "beds": 1.0,
  "minimum_nights": 1.0,
  "neighbourhood_cleansed": "Tower Hamlets",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}'
``` 
Ожидаемый ответ
``` 
"predicted_price":209.49,"input":{"latitude":51.517917,"longitude":-0.074618,"accommodates":5,"bathrooms":1.0,"bedrooms":1.0,"beds":1.0,"minimum_nights":1,"neighbourhood_cleansed":"Tower Hamlets","property_type":"Entire rental unit","room_type":"Entire home/apt"}
```
Оригинальная цена: 192

# Часть 2

Установить зависимости из файла requirements.txt
```
pip install -r requirements.txt
```

## тестирование
Все проверки строятся на моделе models/model.pkl и небольшом срезе данных из s3 в tests/data/sample.csv

Запуск тестов
``` 
pytest -v
``` 

- test_data_prep - Чтение sample.csv, наличие всех нужных колонок, чистка пропусков, положительная цена
- test_pipeline - Применение преобразований Pipeline (без потери строк), корректное количество предсказаний (по числу строк), предсказание на одной строке
- test_save_load - Сериализация через joblib в tmp_path, обратная загрузка, совпадение предсказаний до и после
- test_api - POST /predict возвращает 200 и положительную цену; невалидный JSON возвращает 422; GET /health отвечает {"status": "ok"}

# Сравнение моделей ML (дашборд)
Запуск дашборда
```
streamlit run streamlit/app.py
```

