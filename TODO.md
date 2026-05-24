# TODO

## Forza shape reverse engineering

### Confirmed
- `shape_id = 101` — базовый прямоугольный primitive. В памяти 500-слойный шаблон белых квадратов читается как 500 слоёв с `sid=101`, `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`.
- Внешние primitives вне 500-слойной группы хранятся как обычные transform-based layers (`position/scale/rotation/color/shape_id`) в тех же heap-регионах, что и шаблонная группа.

### Observed in live memory
- При сцене `500 white squares + external gradient square + external triangle` найдены два внешних белых слоя дефолтного размера:
  - `0x22751be2d30` с `shape_id = 213`
  - `0x227517f4000` с `shape_id = 221`
- Оба слоя имеют `color=(255,255,255,255)`, `pos=(0,0)`, `scale=(1,1)`, `rot=0`, `mask=0`.
- Один из них соответствует gradient square, второй — triangle, но текущий снимок сам по себе ещё не позволяет однозначно подписать, какой id к какой фигуре относится без отдельной изоляции по одному primitive за раз.

### Important implication
- Подтверждены transform-based внешние primitives с отдельными `shape_id`, но соответствие `shape_id -> конкретная фигура` для `gradient square` и `triangle` нужно дожать отдельными изолированными сценами.
- Текущий FD6 `triangle` всё равно нельзя считать доказанно совместимым с Forza-export, пока не найден реальный triangle primitive и его shape id.

### Next implementation steps
- Переизолировать gradient square и triangle по отдельности:
  - сцена только с одним external gradient square;
  - сцена только с одним external triangle.
- После повторного изолированного снятия зафиксировать, какой из `shape_id` (`213` или `221`) соответствует triangle, а какой gradient square.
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
