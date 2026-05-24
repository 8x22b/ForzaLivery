# TODO

## Forza shape reverse engineering

### Confirmed
- `shape_id = 101` — базовый прямоугольный primitive. В памяти 500-слойный шаблон белых квадратов читается как 500 слоёв с `sid=101`, `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`.
- Внешние primitives вне 500-слойной группы хранятся как обычные transform-based layers (`position/scale/rotation/color/shape_id`) в тех же heap-регионах, что и шаблонная группа.

### Observed in live memory
- При сцене `500 white squares + external gradient square + external triangle` найдены два внешних белых слоя дефолтного размера с `shape_id = 221`.
- При сцене `500 white squares + external gradient square`, где квадрат есть и в редакторе, и в clipboard, найдены два внешних белых слоя дефолтного размера с `shape_id = 213`.
- Оба слоя имеют `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`, `mask=0`.
- Наиболее вероятная текущая интерпретация:
  - `shape_id = 213` -> gradient square
  - `shape_id = 221` -> gradient triangle
- Дубли появляются из-за editor/clipboard state, а не потому что одна фигура обязана жить в двух разных `shape_id`.
- Даже у двух копий одной и той же gradient shape есть различия в дополнительных полях/указателях внутри layer-struct:
  - заметные различия видны в диапазоне примерно `0x54..0x6C`;
  - также отличаются pointer-like поля начиная примерно с `0x80`.
- Это похоже на один и тот же primitive-тип с разным owner/editor state, а не обязательно на разные subtype-поля формы.

### Important implication
- Подтверждены отдельные `shape_id` как минимум для двух gradient primitives.
- Clipboard/editor state создаёт дубли слоя, поэтому при реверсе надо учитывать owner/state fields и не принимать каждую найденную копию за новую фигуру.
- Текущий FD6 `triangle` всё равно нельзя считать доказанно совместимым с Forza-export, пока не найден реальный triangle primitive и его shape id.

### Next implementation steps
- Добавить поддержку:
  - `shape_id = 213` как gradient square;
  - `shape_id = 221` как gradient triangle.
- Перед записью таких фигур понять, какие дополнительные поля кроме `shape_id` обязательны для корректного editor state, а какие можно безопасно игнорировать.
- Проверить, какие поля меняются при повороте и изменении масштаба одной и той же gradient фигуры.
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
