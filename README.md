# SberAuto Conversion Prediction API

API-сервис для предсказания вероятности целевого действия пользователя на сайте «СберАвтоподписка».

Модель обучена на данных Google Analytics и решает задачу бинарной классификации:

- `0` — целевое действие маловероятно;
- `1` — целевое действие вероятно.

Финальная модель: **LightGBM**  
Метрика качества: **ROC-AUC = 0.71**

## Структура проекта

```text
sberauto_conversion_api/
├── app/
│   ├── api.py
│   ├── model_handler.py
│   └── preprocessing.py
├── models/
│   └── model.pkl
├── examples/
│   └── sample_request.json
├── tests/
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Запуск через Docker

```bash
docker compose up --build
```

После запуска API доступен по адресу:

```text
http://127.0.0.1:8000/docs
```

## Эндпоинты

### GET `/health`

Проверяет, что сервис запущен и модель загружена.

### POST `/predict`

Принимает данные одного визита в формате, близком к таблице `ga_sessions`, и возвращает прогноз.

Пример запроса:

```json
{
  "data": {
    "visit_date": "2021-06-15",
    "visit_time": "12:30:00",
    "visit_number": 2,
    "utm_source": "bByPQxmDaMXgpHeypKSM",
    "utm_medium": "referral",
    "utm_campaign": "LTuZkdKfxRGVceoWkVyg",
    "utm_adcontent": "JNHcPlZPxEMWDnRiyoBf",
    "utm_keyword": "IGUCNvHIlfHpROGcICit",
    "device_category": "mobile",
    "device_os": "Android",
    "device_brand": "Samsung",
    "device_screen_resolution": "412x915",
    "device_browser": "Chrome",
    "geo_country": "Russia",
    "geo_city": "Kazan"
  }
}
```

Пример ответа:

```json
{
  "prediction": 1,
  "probability": 0.793701,
  "threshold": 0.5
}
```

## Как работает preprocessing

API принимает сырые данные визита, а затем автоматически приводит их к формату модели:

- `visit_date` преобразуется в `visit_month` и `visit_day_of_week`;
- `visit_time` преобразуется в `visit_hour`;
- категориальные признаки кодируются в one-hot формат;
- неизвестные категории отправляются в `other`, если такой признак есть;
- итоговый набор признаков выравнивается под список `features`, сохранённый вместе с моделью.

## Локальный запуск без Docker

```bash
pip install -r requirements.txt
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
```

## Проверка

```bash
curl http://127.0.0.1:8000/health
```

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```
