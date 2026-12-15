# VIDEO.md: the input format for PersianCraft

Write your video as VIDEO.md and pass it to `project_create_or_update(video_md=..., capsule_id=...)`.
The parser is strict on purpose: if the file is wrong you get an error that names the field.
Pick the capsule first (`catalog_list(kind="capsules")`); it supplies style, scene type,
beat timing, transition and tone, so you mostly write text.

## File layout

```
---                      <- frontmatter (optional, but recommended)
title: <Persian title>
capsule: <capsule id>
aspect_ratio: 9:16
---
## Beat b1 [hook]        <- one section per beat, in play order; "[hook]" marks the opener
- display: <on-screen caption>
- tts: <what the narrator says>   (optional; defaults to display)

## Beat b2
- display: ...
```

## Frontmatter keys

| key | value |
|---|---|
| `title` | Persian title (required in practice) |
| `id` | safe id `[A-Za-z0-9_-]`, max 64. **Always set a unique id** (or pass `project_id`): Persian-only titles all fall back to the same id, so a second project would overwrite the first |
| `capsule` | capsule id from `catalog_list` (`capsule_id` / `genre_capsule` also accepted) |
| `aspect_ratio` | `9:16` (default) · `16:9` · `1:1` · `4:5` |
| `lang` | `fa` (default) · `en` |
| `tone_id` | `conversational_tehrani` · `fast_viral_explainer` · `suspense_dramatic` · `sarcastic_genz` · `newsreader_doc` (capsule sets a default) |
| `format_profile` | `shorts` (default) · `longform` |
| `safe_zone_profile` | `universal` (default) · `youtube_shorts` · `instagram_reels` · `tiktok` · `triple_safe` · `youtube_16x9` · `aparat_16x9` · `instagram_feed_4x5` · `square_1x1` |
| `duration_band` | `fast_viral` (default) · `deep_explainer` |
| `fps` | `30` or `60` |
| `style_pack_id`, `typography_pack_id`, `brand_kit_id`, `ad_campaign_id` | ids from `catalog_list` / the operator |
| `require_hero_approval` | `true` / `false` (capsules default to `true`) |
| `audio_config`, `disclosure`, `custom_overlays`, `hook_variants`, `extensions` | inline JSON (advanced) |

## Beat bullets

Each bullet is `- key: value`. Only these keys exist:

| key | value | default |
|---|---|---|
| `display` (`display_text`) | on-screen caption, one line | first prose line(s) |
| `tts` (`tts_text`) | narration; may hold eleven_v3 audio tags like `[excited]` | same as display |
| `duration_ms` (`target_duration_ms`) | integer 400–30000 | capsule default (2500) |
| `scene_type` | `blueprint_puppet` · `code_walkthrough` · `comic_drama` · `data_kpi_chart` · `depth_cutout` · `kinetic_typo` · `photo_kenburns` · `product_showcase` · `split_compare` · `whiteboard_stroke` | capsule default |
| `visual_mode` | `vector_motion` · `hero_art` · `real_photo` · `user_upload` · `video_plate` | `vector_motion` |
| `transition_in` | `cut` · `crossfade` · `slide_rtl` · `zoom_through` · `wipe` · `camera_flow` · `whip_pan_rtl` · `whip_pan_ltr` · `match_morph` · `ink_wipe` · `iris_reveal` | capsule default |
| `transition_ms` | integer 0–1200 | 0 for `cut`/`camera_flow` |
| `visual_offset_ms` | integer -600..600 (negative = L-cut, positive = J-cut) | 0 |
| `world_id` | optional shared world identifier for continuous camera carryover | none |
| `tone_tag` | beat tone label (preset id recommended; non-presets warn in lint) | none |
| `camera_preset` | camera move name (`static`, `slow_zoom_in`, `dolly_push`, `pan_rtl`, `puppet_closeup`, `two_shot`, `spotlight_dramatic`, etc.) | `static` |
| `speaker_id`, `voice_id_override` | voice routing (operator ids) | `narrator` |
| `is_hook` | `true` / `false` (or use `[hook]` in the header) | false |
| `scene_props` | inline JSON object for the scene (see below) | none |
| `asset_refs`, `tasl_attributions`, `sfx_cues`, `puppet_state`, `beat_overlays` | inline JSON (advanced) | none |

### Useful `scene_props` per scene (required where marked)

| scene_type | keys |
|---|---|
| `whiteboard_stroke` | `title`, `steps: [{"label","caption"}]` (max 4, **required**) |
| `data_kpi_chart` | `headline`, `value`, `prefix`, `suffix`, `unit`, `decimals`, `bars: [{"label","value","highlight"}]` (`bars` or `value`/`kpi_value` **required**) |
| `product_showcase` | `title`, `tagline`, `price`, `badge`, `cta`, `specs: [{"label","value"}]` (max 4) |
| `split_compare` | `slot_a`/`slot_b: {"title","badge","points":[...]}`, `divider_label` (**required**) |
| `code_walkthrough` | `code` or `lines: [...]`, `language`, `title`, `callout` (`code`/`lines` **required**) |
| `comic_drama` | `headline`, `speaker`, `sfx_text`, `panels: [{"caption","speaker","sfx_text","tone"}]` |
| `photo_kenburns` | `headline`, `caption`, `credit` (images only via declared assets) |
| `kinetic_typo` | `headline`, `text`, `highlight_words: [...]` |

## What the parser repairs for you, and what it refuses

Every repair is listed in `input_repairs` in the `project_create_or_update` result.

| You wrote | Result |
|---|---|
| `- duration:`, `- caption:`, `- text:`, `- narration:`, `- scene:`, `- tone:`, `- transition:`, `- camera:`, `- props:` | read as the canonical key, reported |
| `aspect:`, `style:`, `genre:` in frontmatter | read as `aspect_ratio`, `style_pack_id`, `capsule`, reported |
| Arabic `ي` / `ك`, Arabic digits `٠-٩` (lang `fa`) | folded to `ی` / `ک` / `۰-۹`, reported |
| `می شود`, `نمی دانم`, `کتاب ها`, `رنگ های` (lang `fa`) | half-space inserted, reported |
| `tone_id` without `audio_config` | the tone's voice settings are applied (explicit values win) |
| any other unknown key, `scene_type` or frontmatter `tone_id` | refused with "Did you mean …?" and the allowed list |

## Writing rules that keep quality high

1. Persian letters only: `ی` and `ک`, never Arabic `ي` / `ك`. Use the half-space (ZWNJ, U+200C) in words like `می‌شه`, `کتاب‌ها`.
2. The first beat is the hook: short (about 3–7 words), it promises the payoff.
3. Keep each caption to one short line. Put long explanation in `tts`, not in `display`.
4. Write numbers in `display` with Persian digits; in `tts` you may spell them out.
5. Audio tags such as `[excited]` belong in `tts` only, at most two per beat.
6. Never invent ids: take capsule, tone and scene ids from `catalog_list`.
7. Give every new project its own `id` (ASCII, e.g. `sky_blue_explainer`).
8. Scenes `whiteboard_stroke`, `data_kpi_chart`, `split_compare` and `code_walkthrough` need
   their content in `scene_props` on **every** beat that uses them (steps, bars or a KPI value,
   two compare slots, or code/lines). Without it the beat would show the template's sample data,
   so lint returns `R23_SCENE_CONTENT_MISSING`. For a text-only beat use `- scene_type: kinetic_typo`.

## Examples (one per capsule; each parses and lints without errors)

### persian_explainer

```video-md
---
id: why_sky_blue
title: چرا آسمان آبی است؟
capsule: persian_explainer
aspect_ratio: 9:16
---
## Beat b1 [hook]
- scene_type: kinetic_typo
- display: آسمان واقعاً آبی نیست!
- tts: [excited] آسمان واقعاً آبی نیست!

## Beat b2
- display: نور خورشید همهٔ رنگ‌ها را دارد
- tts: نور خورشید ترکیبی از همهٔ رنگ‌هاست.
- scene_props: {"title": "نور سفید", "steps": [{"label": "قرمز", "caption": "موج بلند"}, {"label": "آبی", "caption": "موج کوتاه"}]}

## Beat b3
- display: هوا نور آبی را بیشتر پخش می‌کند
- tts: مولکول‌های هوا نور آبی را خیلی بیشتر از قرمز پخش می‌کنند.
- scene_props: {"title": "پراکندگی نور", "steps": [{"label": "۱. نور سفید", "caption": "همهٔ رنگ‌ها"}, {"label": "۲. برخورد با هوا", "caption": "آبی بیشتر پخش می‌شود"}]}

## Beat b4
- scene_type: kinetic_typo
- display: برای همین آسمان آبی دیده می‌شود
- tts: برای همین هر جا را نگاه کنی، آبی می‌بینی.
```

### comic_story

```video-md
---
id: lost_key_comic
title: کلید گمشده
capsule: comic_story
aspect_ratio: 9:16
---
## Beat b1 [hook]
- display: کلید درست جلوی چشمش بود
- tts: [whispers] کلید درست جلوی چشمش بود...

## Beat b2
- display: سارا همهٔ خانه را گشت
- tts: سارا همهٔ اتاق‌ها را زیر و رو کرد.
- scene_props: {"headline": "کجاست؟", "speaker": "سارا", "sfx_text": "تق!"}

## Beat b3
- display: کلید روی گردنش آویزان بود!
- tts: و آخر فهمید کلید روی گردن خودش آویزان بوده!
```

### editorial_news

```video-md
---
id: tehran_snow_news
title: بارش برف در تهران
capsule: editorial_news
aspect_ratio: 9:16
---
## Beat b1 [hook]
- display: تهران امشب سفیدپوش می‌شود
- tts: تهران امشب سفیدپوش می‌شود.

## Beat b2
- display: هواشناسی هشدار زرد صادر کرد
- tts: سازمان هواشناسی برای پایتخت هشدار زرد صادر کرده است.
- scene_props: {"headline": "هشدار زرد", "caption": "بارش برف از امشب"}

## Beat b3
- display: از سفرهای غیرضروری پرهیز کنید
- tts: توصیه می‌شود از سفرهای غیرضروری پرهیز کنید.
```

### finance_data

```video-md
---
id: quarterly_sales
title: رشد فروش فصلی
capsule: finance_data
aspect_ratio: 9:16
---
## Beat b1 [hook]
- display: فروش در یک سال دو برابر شد
- tts: فروش در یک سال دو برابر شد.
- scene_props: {"chart_type": "kpi_counter", "value": 100, "prefix": "+", "suffix": "٪", "headline": "رشد فروش"}

## Beat b2
- display: فصل چهارم بهترین فصل بود
- tts: و فصل چهارم بهترین نتیجه را داشت.
- scene_props: {"headline": "فروش فصلی", "bars": [{"label": "فصل ۱", "value": 40}, {"label": "فصل ۲", "value": 55}, {"label": "فصل ۳", "value": 68}, {"label": "فصل ۴", "value": 82, "highlight": true}]}

## Beat b3
- scene_type: kinetic_typo
- display: هدف سال بعد: سه برابر
- tts: هدف سال بعد، سه برابر کردن فروش است.
```

### product_showcase

```video-md
---
id: ava_headphones
title: معرفی هدفون بی‌سیم
capsule: product_showcase
aspect_ratio: 9:16
---
## Beat b1 [hook]
- display: سکوت مطلق در شلوغ‌ترین مترو
- tts: سکوت مطلق، حتی در شلوغ‌ترین مترو.

## Beat b2
- display: حذف نویز فعال و باتری سی‌ساعته
- tts: حذف نویز فعال، با باتری سی ساعته.
- scene_props: {"title": "هدفون آوا", "tagline": "صدای خالص", "specs": [{"label": "باتری", "value": "۳۰ ساعت"}, {"label": "وزن", "value": "۲۵۰ گرم"}]}

## Beat b3
- display: همین حالا سفارش بده
- tts: همین حالا سفارش بده.
```

### cutaway_explainer

```video-md
---
id: steam_valve_cutaway
title: سوپاپ بخار چطور کار می‌کند؟
capsule: cutaway_explainer
aspect_ratio: 9:16
---
## Beat b1 [hook]
- display: این فقط یک قطعه فلزی ساده نیست
- tts: خیلی‌ها فکر می‌کنند این فقط یک قطعه فلزی ساده است.

## Beat b2
- scene_type: data_kpi_chart
- display: فشار دیگ به ۲۵۰ بار می‌رسد
- tts: وقتی بخار داغ جمع می‌شود، فشار داخل محفظه به دویست و پنجاه بار می‌رسد.
- scene_props: {"chart_type": "kpi_counter", "value": 250, "suffix": " بار", "headline": "فشار بحرانی"}

## Beat b3
- display: فنر دقیق سر بزنگاه مسیر را باز می‌کند
- tts: پس فنر داخلی در کسری از ثانیه عقب می‌نشیند و مسیر ایمن را باز می‌کند.
```
