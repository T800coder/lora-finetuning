# Decision A5 Annotation Cheatsheet (hi-IN)

Use this guide alongside `hi_IN_fresh_template.csv` to create a fresh, uncontaminated test set of **100–200 natural Hindi commands**.

## Rules & Tips

1. **Write from scratch in natural Devanagari Hindi** — speak aloud what you would say to a voice assistant (e.g., *"कल सुबह साढ़े छह बजे का अलार्म लगा दो"*). Do **not** copy utterances from MASSIVE (`data/raw/massive-1.1/`) and do **not** generate them with an LLM.
2. **Use `slot_type=value | slot_type=value` in the `slots` column** (or leave `slots` blank when there are zero slots, `[]`). Order matters less than accuracy; repeated slot types are allowed (e.g., `place_name=मुंबई | place_name=दिल्ली`).
3. **Exact substring rule:** Every `value` after `=` must match exact characters inside `utt` (including Devanagari nukta/matra).
4. **Hindi postpositions & time modifiers (stay consistent):**
   - Keep clean entity spans **without** trailing case postpositions (`में`, `का`, `की`, `के`, `को`, `से`, `पर`) — e.g., in `"भारत में समय क्या है"`, write `place_name=भारत` rather than `place_name=भारत में`.
   - Include time-of-day/unit words when they specify the clock time (`time=सुबह छह बजे`, `time=तीन बजे`).
5. **Partial completion is fine:** Every row where `utt` is blank is automatically skipped during CSV validation, though aiming for **100–120 filled rows** (1–2 per intent across most scenarios) makes the contamination guard strong.

---

## All 60 Intents (Grouped by Scenario)

| Scenario | Intent | Common Slots in `train` |
|---|---|---|
| `alarm` | `alarm_query` | `date`, `timeofday`, `time`, `event_name` |
| `alarm` | `alarm_remove` | `time`, `date`, `timeofday`, `alarm_type` |
| `alarm` | `alarm_set` | `time`, `date`, `timeofday`, `event_name` |
| `audio` | `audio_volume_down` | `change_amount`, `device_type` |
| `audio` | `audio_volume_mute` | `time`, `device_type`, `change_amount`, `timeofday` |
| `audio` | `audio_volume_other` | `change_amount` |
| `audio` | `audio_volume_up` | `change_amount`, `device_type`, `song_name`, `media_type` |
| `calendar` | `calendar_query` | `date`, `event_name`, `time`, `timeofday` |
| `calendar` | `calendar_remove` | `date`, `event_name`, `time`, `meal_type` |
| `calendar` | `calendar_set` | `event_name`, `date`, `time`, `person` |
| `cooking` | `cooking_query` | `food_type`, `meal_type` |
| `cooking` | `cooking_recipe` | `food_type`, `ingredient`, `cooking_type`, `drink_type` |
| `datetime` | `datetime_convert` | `place_name`, `time_zone`, `time`, `timeofday` |
| `datetime` | `datetime_query` | `date`, `place_name`, `time_zone`, `event_name` |
| `email` | `email_addcontact` | `email_address`, `person`, `personal_info`, `relation` |
| `email` | `email_query` | `person`, `relation`, `date`, `email_folder` |
| `email` | `email_querycontact` | `person`, `personal_info`, `relation`, `event_name` |
| `email` | `email_sendemail` | `person`, `relation`, `date`, `time` |
| `general` | `general_greet` | `date` |
| `general` | `general_joke` | `joke_type`, `relation`, `date`, `person` |
| `general` | `general_quirky` | `date`, `person`, `place_name`, `event_name` |
| `iot` | `iot_cleaning` | `device_type`, `house_place`, `time`, `date` |
| `iot` | `iot_coffee` | `coffee_type`, `device_type`, `time`, `business_type` |
| `iot` | `iot_hue_lightchange` | `color_type`, `house_place`, `change_amount`, `player_setting` |
| `iot` | `iot_hue_lightdim` | `house_place`, `change_amount`, `device_type`, `color_type` |
| `iot` | `iot_hue_lightoff` | `house_place`, `device_type`, `time`, `color_type` |
| `iot` | `iot_hue_lighton` | `house_place`, `device_type` |
| `iot` | `iot_hue_lightup` | `house_place`, `change_amount`, `device_type` |
| `iot` | `iot_wemo_off` | `device_type`, `house_place` |
| `iot` | `iot_wemo_on` | `device_type`, `house_place` |
| `lists` | `lists_createoradd` | `list_name`, `date`, `event_name`, `person` |
| `lists` | `lists_query` | `list_name`, `date`, `business_name`, `person` |
| `lists` | `lists_remove` | `list_name`, `date`, `person`, `relation` |
| `music` | `music_dislikeness` | `music_descriptor` |
| `music` | `music_likeness` | `music_genre`, `artist_name`, `music_descriptor`, `player_setting` |
| `music` | `music_query` | `artist_name`, `music_genre`, `date`, `song_name` |
| `music` | `music_settings` | `player_setting`, `media_type`, `device_type`, `song_name` |
| `news` | `news_query` | `news_topic`, `media_type`, `place_name`, `date` |
| `play` | `play_audiobook` | `player_setting`, `audiobook_name`, `media_type`, `audiobook_author` |
| `play` | `play_game` | `game_name`, `device_type`, `game_type` |
| `play` | `play_music` | `artist_name`, `music_genre`, `song_name`, `playlist_name` |
| `play` | `play_podcasts` | `podcast_descriptor`, `podcast_name`, `player_setting`, `person` |
| `play` | `play_radio` | `radio_name`, `app_name`, `music_genre`, `person` |
| `qa` | `qa_currency` | `currency_name`, `date`, `place_name` |
| `qa` | `qa_definition` | `definition_word` |
| `qa` | `qa_factoid` | `person`, `place_name`, `artist_name`, `event_name` |
| `qa` | `qa_maths` | `date`, `general_frequency` |
| `qa` | `qa_stock` | `business_name`, `date`, `news_topic`, `currency_name` |
| `recommendation` | `recommendation_events` | `place_name`, `date`, `event_name`, `timeofday` |
| `recommendation` | `recommendation_locations` | `business_type`, `place_name`, `food_type`, `business_name` |
| `recommendation` | `recommendation_movies` | `place_name`, `movie_name`, `movie_type`, `date` |
| `social` | `social_post` | `media_type`, `business_name`, `event_name`, `person` |
| `social` | `social_query` | `media_type`, `date`, `person`, `relation` |
| `takeaway` | `takeaway_order` | `food_type`, `business_name`, `order_type`, `business_type` |
| `takeaway` | `takeaway_query` | `order_type`, `business_name`, `business_type`, `food_type` |
| `transport` | `transport_query` | `place_name`, `transport_type`, `date`, `time` |
| `transport` | `transport_taxi` | `transport_type`, `transport_agency`, `place_name`, `time` |
| `transport` | `transport_ticket` | `transport_type`, `place_name`, `date`, `time` |
| `transport` | `transport_traffic` | `place_name`, `date`, `timeofday`, `time` |
| `weather` | `weather_query` | `weather_descriptor`, `date`, `place_name`, `timeofday` |

---

## All 55 Valid Slot Types

| Slot Type | Meaning / Examples |
|---|---|
| `alarm_type` | Kind of alarm or reminder sound/label |
| `app_name` | Application or software name (e.g., WhatsApp, Spotify) |
| `artist_name` | Singer, band, or music composer |
| `audiobook_author` | Author of an audiobook |
| `audiobook_name` | Title of an audiobook |
| `business_name` | Named shop, restaurant, bank, or company |
| `business_type` | Category of place/business (e.g., cafe, pharmacy, bank) |
| `change_amount` | Numeric or relative step for volume/brightness/temperature |
| `coffee_type` | Type of coffee drink (e.g., espresso, latte) |
| `color_type` | Colour name (e.g., नीली, लाल) |
| `cooking_type` | Cooking method (e.g., boil, bake, fry) |
| `currency_name` | Currency unit or symbol (e.g., रुपये, डॉलर, INR) |
| `date` | Calendar date or day expression (e.g., कल, अगले सोमवार, 15 अगस्त) |
| `definition_word` | Word or phrase whose meaning is requested |
| `device_type` | Smart device or appliance (e.g., टीवी, लाइट, एसी, फ़ोन) |
| `drink_type` | Beverage name (e.g., चाय, पानी, जूस) |
| `email_address` | Email address |
| `email_folder` | Mailbox folder name (e.g., इनबॉक्स, स्पैम) |
| `event_name` | Calendar event, meeting, reminder, or task title |
| `food_type` | Dish or food item (e.g., पनीर टिक्का, समोसा, पिज़्ज़ा) |
| `game_name` | Specific video/board game title |
| `game_type` | Genre or category of game |
| `general_frequency` | Repeat schedule (e.g., हर रोज़, हर हफ्ते) |
| `house_place` | Room or area in a home (e.g., बेडरूम, किचन, लिविंग रूम) |
| `ingredient` | Recipe ingredient (e.g., टमाटर, अदरक, चीनी) |
| `joke_type` | Topic or style of joke |
| `list_name` | Name of a shopping or to-do list (e.g., ग्रोसरी, काम की सूची) |
| `meal_type` | Meal slot (e.g., नाश्ता, लंच, डिनर) |
| `media_type` | Medium/platform/format (e.g., ट्विटर, पॉडकास्ट, न्यूज़) |
| `movie_name` | Film title |
| `movie_type` | Movie genre (e.g., कॉमेडी, थ्रिलर) |
| `music_album` | Music album title |
| `music_descriptor` | Non-genre music qualifier (e.g., लेटेस्ट, सुकून भरा) |
| `music_genre` | Music style/genre (e.g., क्लासिकल, रैप, सूफी) |
| `news_topic` | News subject or category (e.g., क्रिकेट, राजनीति, टेक) |
| `order_type` | Delivery or pickup mode (e.g., डिलीवरी, टेकअवे) |
| `person` | Person name (e.g., राहुल, प्रिया, माँ) |
| `personal_info` | Contact/account field (e.g., फ़ोन नंबर, ईमेल, पता) |
| `place_name` | City, state, country, or landmark (e.g., मुंबई, दिल्ली, इंडिया गेट) |
| `player_setting` | Playback action/state (e.g., पॉज़, अगला, रीपीट, शफ़ल) |
| `playlist_name` | User playlist title |
| `podcast_descriptor` | Podcast qualifier (e.g., नया एपिसोड) |
| `podcast_name` | Podcast title |
| `radio_name` | Radio station or FM channel name |
| `relation` | Family/social relationship (e.g., भाई, दोस्त, मम्मी) |
| `song_name` | Song track title |
| `sport_type` | Sport name (e.g., क्रिकेट, बैडमिंटन) |
| `time` | Clock time or duration (e.g., सात बजे, आधा घंटा) |
| `time_zone` | Time zone name/code (e.g., IST, PST) |
| `timeofday` | Part of day without exact clock (e.g., सुबह, शाम, दोपहर) |
| `transport_agency` | Airline, cab, or transit operator (e.g., इंडिगो, उबर, IRCTC) |
| `transport_descriptor` | Route/traffic qualifier (e.g., सबसे तेज़, कम ट्रैफ़िक) |
| `transport_name` | Named train/flight/route (e.g., राजधानी एक्सप्रेस) |
| `transport_type` | Vehicle or mode (e.g., ट्रेन, मेट्रो, बस, कैब, फ़्लाइट) |
| `weather_descriptor` | Weather condition (e.g., बारिश, धूप, ठंड, कोहरा) |
