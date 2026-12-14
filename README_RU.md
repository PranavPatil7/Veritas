# Guardian of Truth

**Guardian of Truth** — white-box детектор фактологических галлюцинаций в `GigaChat3-10B`. Система использует один teacher-forced forward pass, извлекает uncertainty-признаки и hidden states, а затем оценивает вероятность галлюцинации компактной логистической регрессией.

Проект занял **2 место в треке Sber на Purple Hack 2026**. Лучший зафиксированный public-development PR-AUC — **0.8541**, финальный вектор — **174 признака**, ключевые слои — `L3/L9/L15`.

> Точное воспроизведение `0.8541` одной командой не заявляется: в публичном архиве отсутствуют финальный synthetic-корпус, feature caches и официальный scorer export.

## Авторство исследования

Я самостоятельно выполнил всё решение для трека Sber — от постановки экспериментов и данных до финальной реализации:

- обнаружение проблемы с исходной разметкой;
- перестройка датасета и анализ классов ошибок;
- разработка hidden-state probing и uncertainty-признаков;
- contrast directions, layer sweep и абляции;
- проверка LightGBM, MLP, self-consistency, router features и других отрицательных гипотез;
- выбор финальной архитектуры под ограничение времени;
- восстановление экспериментального журнала, ограничений и воспроизводимости.

## Что находится в репозитории

- рабочий Python-пакет в `src/guardian_of_truth/`;
- тесты;
- конфиги финального и воспроизводимого варианта;
- три тренировочных CSV и public benchmark;
- реальные таблицы tuning-экспериментов;
- оригинальный хакатонный код в `archive/original_submission/`;
- полный research report и experiment log.

## Быстрая проверка

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
guardian-truth inspect-data
guardian-truth verify
```

## Документация

- [Research report](docs/research_report.md)
- [Experiment log](docs/experiment_log.md)
- [Architecture](docs/architecture.md)
- [Code walkthrough](docs/code_walkthrough.md)
- [Evidence map](docs/evidence.md)
- [Reproducibility](docs/reproducibility.md)
