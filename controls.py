"""Wspólna obsługa wejścia i pętla klatek dla trybów interaktywnych (LunarView, SpaceShip)."""
import time

from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser

# Skróty domyślne pyvista/VTK, które kolidowałyby ze sterowaniem (q = zamknij, w = siatka, e = wyjście...)
_DEFAULT_KEYS = ('q', 'b', 'v', 'C', 'f', 'F1', 'F3', 'r', 'w', 's', 'e', 'x', 'p', 'g', 'a', 'd',
                 'plus', 'minus', 'equal', 'KP_Add', 'KP_Subtract',
                 'Up', 'Down', 'Left', 'Right', 'space', 'Escape')
_PLUS = ('plus', 'equal', 'kp_add')
_MINUS = ('minus', 'underscore', 'kp_subtract')


class Keys:
    """Stan klawiszy: keys('w') – czy wciśnięty; keys.take() – zdarzenia naciśnięć od ostatniej klatki."""

    def __init__(self, plotter):
        self.down = set()
        self.pressed = []
        self.alive = True
        self.escape = False                      # Esc = powrót (do globusa) zamiast zamknięcia okna
        it = plotter.iren.interactor
        it.RemoveObservers('CharEvent')
        for key in _DEFAULT_KEYS:
            try:
                plotter.clear_events_for_key(key)
            except (KeyError, ValueError, AttributeError):
                pass
        it.AddObserver('KeyPressEvent', self._press)
        it.AddObserver('KeyReleaseEvent', self._release)
        it.AddObserver('ExitEvent', lambda *_: setattr(self, 'alive', False))

    def _press(self, obj, _event):
        key = obj.GetKeySym().lower()
        if key not in self.down:
            self.pressed.append(key)
        self.down.add(key)

    def _release(self, obj, _event):
        key = obj.GetKeySym().lower()
        self.down.discard(key)
        for group in (_PLUS, _MINUS):            # Shift zmienia keysym między naciśnięciem a puszczeniem
            if key in group:
                self.down.difference_update(group)

    def __call__(self, *names):
        return any(n in self.down for n in names)

    def take(self):
        ev, self.pressed = self.pressed, []
        return ev


def _closed(p):
    return getattr(p, '_closed', False) or getattr(p, 'render_window', None) is None


def run(p, keys, update, fps=60):
    """Własna pętla klatek: update(dt, keys) -> rysowanie -> ograniczenie do `fps`."""
    p.show(interactive_update=True, auto_close=False)
    it = p.iren.interactor
    it.SetInteractorStyle(vtkInteractorStyleUser())   # bez domyślnej kamery trackball
    it.RemoveObservers('CharEvent')                   # show() ponownie instaluje skróty VTK
    interval = 1.0 / fps
    last = time.perf_counter()
    while keys.alive and not _closed(p):
        now = time.perf_counter()
        dt = min(now - last, 0.1)
        last = now
        update(dt, keys)
        try:
            p.update(stime=1, force_redraw=True)
        except (AttributeError, RuntimeError):   # okno zamknięte przez użytkownika
            break
        spare = interval - (time.perf_counter() - now)
        if spare > 0:
            time.sleep(spare)
    try:
        p.close()
    except (AttributeError, RuntimeError):
        pass
