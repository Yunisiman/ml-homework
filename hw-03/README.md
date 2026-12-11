# Практическая работа № 3. Методы оптимизации в машинном обучении

Юнис Иманов

[Ноутбук с расчётами и выводами](Report.ipynb). Отчёт строит графики задания 8 по сохранённым траекториям из `results/`.

## Запуск

Из каталога работы установите зависимости в среде Python 3.12.

```bash
python -m pip install -r requirements.txt
```

Откройте ноутбук в Jupyter и выполните все ячейки с чистого ядра.

Для повторной оптимизации из задания 8 поместите в `data/` три файла с сайта LIBSVM. Размеры и SHA-256 приведены в [DATA_MANIFEST.csv](DATA_MANIFEST.csv).

- [w8a](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a)
- [gisette_scale.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2)
- [real-sim.bz2](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/real-sim.bz2)

Запустите `python experiment_8.py` из каталога работы. Для метода Ньютона на real-sim рекомендуется 12–16 ГиБ свободной памяти.

Предварительные тесты запускаются командой `python -m pytest presubmit_tests.py`.
