# TODO

## Forza shape reverse engineering

### Confirmed
- `shape_id = 101` — базовый прямоугольный primitive. В памяти 500-слойный шаблон белых квадратов читается как 500 слоёв с `sid=101`, `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`.
- `shape_id = 103` — отдельный белый треугольный primitive. Найден как внешний слой рядом с 500-слойной группой; хранится как обычный transform-based layer (`position/scale/rotation/color/shape_id`), а не как произвольный triangle с тремя вершинами.

### Important implication
- Текущий FD6 `triangle` не совпадает с тем, как Forza хранит треугольник.
- Для игрового экспорта нужно разделить:
  - arbitrary vertex-triangle из генератора/preview;
  - Forza primitive triangle (`shape_id=103`) как отдельную экспортную фигуру.

### Next implementation steps
- Добавить поддержку `shape_id=103` в Forza-export path.
- Не маппить произвольный vertex-based `triangle` напрямую в память игры.
- Спроектировать отдельный `forza_triangle` primitive с `x/y/scale/rotation/color`.
- После этого решить, как конвертировать engine-triangle:
  - либо в `forza_triangle`, если геометрия достаточно близка;
  - либо в `rotated_rectangle` / другие primitive-комбинации;
  - либо честно исключать из Forza-safe preset'ов.

## Gradient shapes reverse engineering

### Current state
- Пользователь подтвердил, что в редакторе Forza есть отдельная вкладка `GRADIENT SHAPES`.
- Уже добавлен для исследования gradient-square primitive.

### Highest-priority shapes to capture next
- Gradient triangle:
  нужен для проверки, это отдельный `shape_id` для triangle primitive или gradient flag/variant поверх него.
- Vertical gradient rectangle:
  поможет понять, кодируется ли направление градиента через rotation того же primitive или это отдельный shape id.
- Radial gradient circle:
  важен для теней, бликов и мягких anime-переходов.
- Soft glow / blurred circle:
  потенциально очень выгоден для освободжения бюджета обычных шейпов на мягких переходах.

### Lower priority
- Decorative stars, flames, checker/fabric patterns:
  полезны позже, но не критичны для базового image-to-vinyl pipeline.

### Recommended capture protocol
- Открывать 500-слойный белый квадратный шаблон как baseline.
- Добавлять ровно один внешний gradient shape поверх него.
- Снимать:
  - `shape_id`
  - `position`
  - `scale`
  - `rotation`
  - `color`
  - все байты рядом со слоем, которые отличаются от baseline `sid=101`.
- Повторять для разных поворотов/размеров, чтобы отделить `rotation` от возможных gradient-specific полей.
