"""Оформление графиков и явный запуск скриптов из ноутбуков 03–05."""
import os
import subprocess
import sys

import matplotlib.pyplot as plt

from study import ROOT

ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
text_deps = ROOT / '.cache/course_study/text-deps'
if text_deps.is_dir():
    previous = ENV.get('PYTHONPATH')
    ENV['PYTHONPATH'] = os.pathsep.join([str(text_deps), previous] if previous else [str(text_deps)])


def run(script, *args, env=None):
    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)],
                   cwd=ROOT, env=env or ENV, check=True)


def setup_plots():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.dpi': 120,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True, 'axes.titleweight': 'bold', 'grid.alpha': 0.25})


NAMES = {'base': 'Исходные', 'base_manual': '+ ручное',
         'base_synthetic': '+ синтетика', 'base_both': '+ оба',
         'base_synthetic_matched_volume': 'Контроль объёма'}
COLORS = dict(zip(NAMES, ['#3c5569', '#54847d', '#3877a6', '#ad603e', '#806ca1']))
