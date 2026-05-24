# TODO

## Forza shape reverse engineering

### Confirmed
- `shape_id = 101` — базовый прямоугольный primitive. В памяти 500-слойный шаблон белых квадратов читается как 500 слоёв с `sid=101`, `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`.
- `shape_id = 103` — gradient square primitive. Найден как отдельный внешний белый слой рядом с 500-слойной группой; хранится как обычный transform-based layer (`position/scale/rotation/color/shape_id`).

### Important implication
- Подтверждён только transform-based gradient square, а не triangle.
- Треугольный Forza primitive пока не подтверждён и требует отдельного снятия из памяти.
- Текущий FD6 `triangle` всё равно нельзя считать доказанно совместимым с Forza-export, пока не найден реальный triangle primitive и его shape id.

### Next implementation steps
- Добавить поддержку `shape_id=103` в Forza-export path как gradient square primitive.
- Найти отдельный Forza triangle primitive и его `shape_id` до любых изменений triangle-export.
- Не маппить произвольный vertex-based `triangle` напрямую в память игры, пока triangle primitive не подтверждён.
- После нахождения triangle primitive решить, как конвертировать engine-triangle:
  - либо в `forza_triangle`, если геометрия достаточно близка;
  - либо в `rotated_rectangle` / другие primitive-комбинации;
  - либо честно исключать из Forza-safe preset'ов.

## Gradient shapes reverse engineering

### Current state
- Пользователь подтвердил, что в редакторе Forza есть отдельная вкладка `GRADIENT SHAPES`.
- Уже добавлен для исследования gradient-square primitive.

### Highest-priority shapes to capture next
- Gradient triangle:
  нужен для проверки, существует ли отдельный gradient triangle primitive и какой у него `shape_id`.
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
