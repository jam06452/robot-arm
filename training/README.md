# training

Simulated pick-and-place policy training for the SO-101 (MuJoCo). `code/` holds the scripts, `data/` the demonstrations, `models/` the checkpoints and `reports/` the evaluations.

```
pip install -r requirements.txt
python3 code/train_policy.py collect
python3 code/train_policy.py train
python3 code/train_policy.py evaluate
```

View the scene: `python3 code/view_robot_table.py`
