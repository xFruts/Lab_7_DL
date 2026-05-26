# Lab 7: YOLO Vehicle Counter

Cистема подсчета количества автомобилей на видео с помощью YOLO + трекинга.

## Запуск

```bash
python -m pip install -r requirements.txt
python count_vehicles.py --source video/sample.mp4
```

Датасет взял в kaggle. Там несколько видео трафика

По умолчанию считаются классы `car`, `motorcycle`, `bus`, `truck`.
Итоговый ролик сохраняется в `runs/counts/output.mp4`.
