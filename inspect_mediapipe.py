import mediapipe as mp
import mediapipe.tasks.python as tasks
import mediapipe.tasks.python.vision as vision
print('mediapipe', mp)
print('mediapipe file', getattr(mp, '__file__', None))
print('mediapipe version', getattr(mp, '__version__', None))
print('has solutions', hasattr(mp, 'solutions'))
print('tasks module', tasks)
print('vision module', vision)
print('tasks dir sample', [n for n in dir(tasks) if 'pose' in n.lower() or 'vision' in n.lower()][:40])
print('vision dir sample', [n for n in dir(vision) if 'landmarker' in n.lower() or 'pose' in n.lower()][:40])
