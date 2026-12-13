from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import OUT_ROOT, log, upload_to_gdrive


CATEGORIES_53 = {
    1: {
        'avito_id': 1,
        'vertical': 'Служебная',
        'name': 'Неиспользуемая (архивная категория)',
        'examples': 'прочие архивные объявления',
        'confidence': 'high',
    },
    2: {
        'avito_id': 9,
        'vertical': 'Транспорт',
        'name': 'Автомобили',
        'examples': 'легковые автомобили с пробегом и новые',
        'confidence': 'exact',
    },
    3: {
        'avito_id': 10,
        'vertical': 'Транспорт',
        'name': 'Запчасти и аксессуары',
        'examples': 'автозапчасти, шины, диски, аксессуары',
        'confidence': 'exact',
    },
    4: {
        'avito_id': 11,
        'vertical': 'Транспорт',
        'name': 'Водный транспорт',
        'examples': 'лодки ПВХ, катера, лодочные моторы, гидроциклы',
        'confidence': 'exact',
    },
    5: {
        'avito_id': 14,
        'vertical': 'Транспорт',
        'name': 'Мотоциклы и мототехника',
        'examples': 'мотоциклы, скутеры, квадроциклы, снегоходы',
        'confidence': 'exact',
    },
    6: {
        'avito_id': 19,
        'vertical': 'Для дома и дачи',
        'name': 'Ремонт и строительство',
        'examples': 'стройматериалы, электроинструмент, сантехника, двери',
        'confidence': 'exact',
    },
    7: {
        'avito_id': 20,
        'vertical': 'Для дома и дачи',
        'name': 'Мебель и интерьер',
        'examples': 'диваны, шкафы, столы, кухни, декор',
        'confidence': 'exact',
    },
    8: {
        'avito_id': 21,
        'vertical': 'Для дома и дачи',
        'name': 'Бытовая техника',
        'examples': 'холодильники, стиральные машины, пылесосы, плиты',
        'confidence': 'exact',
    },
    9: {
        'avito_id': 23,
        'vertical': 'Недвижимость',
        'name': 'Комнаты',
        'examples': 'аренда и продажа комнат',
        'confidence': 'exact',
    },
    10: {
        'avito_id': 24,
        'vertical': 'Недвижимость',
        'name': 'Квартиры',
        'examples': 'покупка и аренда квартир, новостройки и вторичка',
        'confidence': 'exact',
    },
    11: {
        'avito_id': 25,
        'vertical': 'Недвижимость',
        'name': 'Дома, дачи, коттеджи',
        'examples': 'загородные дома, дачи, коттеджи, таунхаусы',
        'confidence': 'exact',
    },
    12: {
        'avito_id': 26,
        'vertical': 'Недвижимость',
        'name': 'Земельные участки',
        'examples': 'участки ИЖС, СНТ, сельхозназначения',
        'confidence': 'exact',
    },
    13: {
        'avito_id': 27,
        'vertical': 'Личные вещи',
        'name': 'Одежда, обувь, аксессуары',
        'examples': 'мужская и женская одежда, обувь, сумки',
        'confidence': 'exact',
    },
    14: {
        'avito_id': 28,
        'vertical': 'Личные вещи',
        'name': 'Часы и украшения',
        'examples': 'наручные часы, ювелирные изделия, бижутерия',
        'confidence': 'exact',
    },
    15: {
        'avito_id': 29,
        'vertical': 'Личные вещи',
        'name': 'Детская одежда и обувь',
        'examples': 'одежда и обувь для детей и подростков',
        'confidence': 'exact',
    },
    16: {
        'avito_id': 30,
        'vertical': 'Личные вещи',
        'name': 'Товары для детей и игрушки',
        'examples': 'коляски, автокресла, кроватки, детские игрушки',
        'confidence': 'exact',
    },
    17: {
        'avito_id': 31,
        'vertical': 'Электроника',
        'name': 'Настольные компьютеры',
        'examples': 'системные блоки, игровые ПК, моноблоки',
        'confidence': 'exact',
    },
    18: {
        'avito_id': 32,
        'vertical': 'Электроника',
        'name': 'Аудио и видео',
        'examples': 'телевизоры, наушники, колонки, акустика, усилители',
        'confidence': 'exact',
    },
    19: {
        'avito_id': 33,
        'vertical': 'Хобби и отдых',
        'name': 'Билеты и путешествия',
        'examples': 'билеты на концерты, театр, спорт, туры и путёвки',
        'confidence': 'exact',
    },
    20: {
        'avito_id': 34,
        'vertical': 'Хобби и отдых',
        'name': 'Велосипеды',
        'examples': 'горные, городские, детские велосипеды и велозапчасти',
        'confidence': 'exact',
    },
    21: {
        'avito_id': 36,
        'vertical': 'Хобби и отдых',
        'name': 'Коллекционирование',
        'examples': 'монеты, марки, антиквариат, винтаж, фигурки',
        'confidence': 'exact',
    },
    22: {
        'avito_id': 38,
        'vertical': 'Хобби и отдых',
        'name': 'Музыкальные инструменты',
        'examples': 'гитары, синтезаторы, пианино, ударные, студийное оборудование',
        'confidence': 'exact',
    },
    23: {
        'avito_id': 39,
        'vertical': 'Хобби и отдых',
        'name': 'Спорт и отдых',
        'examples': 'тренажёры, лыжи, сноуборды, палатки, фитнес, туризм',
        'confidence': 'exact',
    },
    24: {
        'avito_id': 40,
        'vertical': 'Для бизнеса',
        'name': 'Оборудование для бизнеса',
        'examples': 'торговое, промышленное, ресторанное, строительное оборудование',
        'confidence': 'exact',
    },
    25: {
        'avito_id': 42,
        'vertical': 'Недвижимость',
        'name': 'Коммерческая недвижимость',
        'examples': 'офисы, склады, торговые помещения, помещения свободного назначения',
        'confidence': 'exact',
    },
    26: {
        'avito_id': 81,
        'vertical': 'Транспорт',
        'name': 'Грузовики и спецтехника',
        'examples': 'грузовые автомобили, тракторы, экскаваторы, погрузчики, прицепы',
        'confidence': 'exact',
    },
    27: {
        'avito_id': 82,
        'vertical': 'Для дома и дачи',
        'name': 'Продукты питания',
        'examples': 'фермерские продукты, мёд, мясо, овощи, торты на заказ',
        'confidence': 'exact',
    },
    28: {
        'avito_id': 83,
        'vertical': 'Хобби и отдых',
        'name': 'Книги и журналы',
        'examples': 'художественная литература, учебники, комиксы, журналы',
        'confidence': 'exact',
    },
    29: {
        'avito_id': 84,
        'vertical': 'Электроника',
        'name': 'Телефоны',
        'examples': 'смартфоны iPhone, Samsung, Xiaomi, кнопочные телефоны, аксессуары',
        'confidence': 'exact',
    },
    30: {
        'avito_id': 85,
        'vertical': 'Недвижимость',
        'name': 'Гаражи и машиноместа',
        'examples': 'продажа и аренда гаражей, парковочных мест',
        'confidence': 'exact',
    },
    31: {
        'avito_id': 86,
        'vertical': 'Недвижимость',
        'name': 'Недвижимость за рубежом',
        'examples': 'квартиры, виллы и апартаменты за границей',
        'confidence': 'exact',
    },
    32: {
        'avito_id': 87,
        'vertical': 'Для дома и дачи',
        'name': 'Посуда и товары для кухни',
        'examples': 'сервизы, кастрюли, сковороды, кухонная утварь, фарфор',
        'confidence': 'exact',
    },
    33: {
        'avito_id': 88,
        'vertical': 'Личные вещи',
        'name': 'Красота и здоровье',
        'examples': 'парфюмерия, косметика, приборы для ухода, товары для здоровья',
        'confidence': 'exact',
    },
    34: {
        'avito_id': 89,
        'vertical': 'Животные',
        'name': 'Собаки',
        'examples': 'щенки, взрослые собаки разных пород',
        'confidence': 'exact',
    },
    35: {
        'avito_id': 90,
        'vertical': 'Животные',
        'name': 'Кошки',
        'examples': 'котята и кошки разных пород',
        'confidence': 'exact',
    },
    36: {
        'avito_id': 91,
        'vertical': 'Животные',
        'name': 'Птицы',
        'examples': 'попугаи, куры, сельскохозяйственная и декоративная птица',
        'confidence': 'exact',
    },
    37: {
        'avito_id': 92,
        'vertical': 'Животные',
        'name': 'Аквариум',
        'examples': 'аквариумы, аквариумные рыбки, фильтры, водные растения',
        'confidence': 'exact',
    },
    38: {
        'avito_id': 93,
        'vertical': 'Животные',
        'name': 'Другие животные',
        'examples': 'сельскохозяйственные животные, грызуны, кролики, пчёлы, рептилии',
        'confidence': 'exact',
    },
    39: {
        'avito_id': 94,
        'vertical': 'Животные',
        'name': 'Товары для животных',
        'examples': 'корма, клетки, лежанки, переноски, поводки, наполнители',
        'confidence': 'exact',
    },
    40: {
        'avito_id': 96,
        'vertical': 'Электроника',
        'name': 'Планшеты и электронные книги',
        'examples': 'iPad, Android-планшеты, электронные ридеры',
        'confidence': 'exact',
    },
    41: {
        'avito_id': 97,
        'vertical': 'Электроника',
        'name': 'Игры, приставки и программы',
        'examples': 'PlayStation, Xbox, Nintendo, видеоигры, геймпады',
        'confidence': 'exact',
    },
    42: {
        'avito_id': 98,
        'vertical': 'Электроника',
        'name': 'Ноутбуки',
        'examples': 'ноутбуки MacBook, Asus, Lenovo, игровые и офисные ноутбуки',
        'confidence': 'exact',
    },
    43: {
        'avito_id': 99,
        'vertical': 'Электроника',
        'name': 'Оргтехника и расходники',
        'examples': 'принтеры, МФУ, сканеры, картриджи, офисная техника',
        'confidence': 'exact',
    },
    44: {
        'avito_id': 101,
        'vertical': 'Электроника',
        'name': 'Товары для компьютера',
        'examples': 'видеокарты, процессоры, мониторы, клавиатуры, комплектующие ПК',
        'confidence': 'exact',
    },
    45: {
        'avito_id': 102,
        'vertical': 'Хобби и отдых',
        'name': 'Охота и рыбалка',
        'examples': 'спиннинги, катушки, снасти, эхолоты, снаряжение для охоты и рыбалки',
        'confidence': 'exact',
    },
    46: {
        'avito_id': 105,
        'vertical': 'Электроника',
        'name': 'Фототехника',
        'examples': 'фотоаппараты, объективы, вспышки, штативы, видеокамеры',
        'confidence': 'exact',
    },
    47: {
        'avito_id': 106,
        'vertical': 'Для дома и дачи',
        'name': 'Растения',
        'examples': 'комнатные растения, рассада, саженцы, семена, цветы',
        'confidence': 'exact',
    },
    48: {
        'avito_id': 111,
        'vertical': 'Работа',
        'name': 'Вакансии',
        'examples': 'постоянная и удалённая работа, предложения работодателей',
        'confidence': 'exact',
    },
    49: {
        'avito_id': 112,
        'vertical': 'Работа',
        'name': 'Резюме',
        'examples': 'резюме соискателей и специалистов',
        'confidence': 'exact',
    },
    50: {
        'avito_id': 114,
        'vertical': 'Услуги',
        'name': 'Предложение услуг',
        'examples': 'ремонт, грузоперевозки, красота, обучение, мастер на час',
        'confidence': 'exact',
    },
    51: {
        'avito_id': 116,
        'vertical': 'Для бизнеса',
        'name': 'Готовый бизнес',
        'examples': 'продажа готового бизнеса, ПВЗ, кафе, франшизы',
        'confidence': 'exact',
    },
    52: {
        'avito_id': 117,
        'vertical': 'Недвижимость',
        'name': 'Отели и посуточная аренда жилья',
        'examples': 'бронирование отелей, гостиниц, апартаментов и жилья посуточно',
        'confidence': 'high',
    },
    53: {
        'avito_id': 118,
        'vertical': 'Работа',
        'name': 'Подработка и смены',
        'examples': 'разовые смены, временная подработка рядом с домом',
        'confidence': 'high',
    },
}

EVENTS_10 = {
    1: {
        'en_name': 'item_view',
        'ru_name': 'просмотр объявления',
        'funnel_stage': 1,
        'is_deep': False,
        'evidence': '51.9% share, prec=0.712, entry point from feed/search S1/S2',
    },
    2: {
        'en_name': 'card_interact_a',
        'ru_name': 'изучение карточки и фотографий объявления',
        'funnel_stage': 2,
        'is_deep': False,
        'evidence': '11.6% share, src=0, symmetric ping-pong with T3 (18M), peaks in travel/phones/services',
    },
    3: {
        'en_name': 'card_interact_b',
        'ru_name': 'переход к деталям и условиям в карточке',
        'funnel_stage': 2,
        'is_deep': False,
        'evidence': '10.8% share, src=0, symmetric ping-pong with T2 (19M), feeds into T5/T7',
    },
    4: {
        'en_name': 'favorite_add',
        'ru_name': 'добавление объявления в избранное',
        'funnel_stage': 3,
        'is_deep': True,
        'evidence': '9.3% share, prec=0.392, available from feed S1/S2/S3, peaks 2.9x in real estate & hotels',
    },
    5: {
        'en_name': 'delivery_cart_a',
        'ru_name': 'добавление товара в корзину или переход к доставке',
        'funnel_stage': 3,
        'is_deep': True,
        'evidence': '4.4% share, peaks 2.65x in Books/Beauty/Kids clothes (Avito Delivery), precedes T8 10M vs 5.7M',
    },
    6: {
        'en_name': 'delivery_cart_b',
        'ru_name': 'просмотр условий Авито Доставки и оформление',
        'funnel_stage': 3,
        'is_deep': True,
        'evidence': '4.1% share, symmetric with T5 (14M), peaks 2.62x in Books/Beauty/Kids, precedes T8 8.1M vs 4.0M',
    },
    7: {
        'en_name': 'contact_intent',
        'ru_name': 'открытие контактов, показ телефона или отклик',
        'funnel_stage': 4,
        'is_deep': True,
        'evidence': '3.7% share, available from feed S1/S2/S3, peaks 3.0x in Services/Vacancies/Resumes, feeds into T9',
    },
    8: {
        'en_name': 'delivery_checkout',
        'ru_name': 'подтверждение заказа с Авито Доставкой или чат по доставке',
        'funnel_stage': 4,
        'is_deep': True,
        'evidence': '2.6% share, prec=0.363 (terminal of T5/T6 delivery cluster), peaks 2.45x in Beauty/Books/Kids',
    },
    9: {
        'en_name': 'direct_contact',
        'ru_name': 'звонок или сообщение продавцу',
        'funnel_stage': 5,
        'is_deep': True,
        'evidence': '1.2% share, prec=0.400, follows T7 (1.09M vs 0.77M), peaks 4.6x in Animals/Resumes',
    },
    10: {
        'en_name': 'terminal_action',
        'ru_name': 'завершающий целевой контакт или заявка на сделку',
        'funnel_stage': 6,
        'is_deep': True,
        'evidence': '0.44% share, prec=0.146 (strongest terminal ratio: 2.1M preceded by T1 vs 0.28M followed), peaks in Trucks/Animals/Cars',
    },
}


def main() -> None:
    tax_dir = OUT_ROOT / 'taxonomy'
    prof = json.loads((tax_dir / 'empirical_profiles.json').read_text())

    cats_out = {}
    for cid in range(1, 54):
        entry = dict(CATEGORIES_53[cid])
        entry['empirical'] = prof['categories'][str(cid)]
        cats_out[str(cid)] = entry

    events_out = {}
    for tid in range(1, 11):
        entry = dict(EVENTS_10[tid])
        entry['empirical'] = prof['event_types'][str(tid)]
        events_out[str(tid)] = entry

    sources_out = {}
    for sid_s, sp in prof['event_sources'].items():
        sid = int(sid_s)
        role = 'in_card_or_unknown'
        if sid == 1:
            role = 'primary_search_or_recs_feed'
        elif sid == 2:
            role = 'secondary_recs_or_search'
        elif sid == 3:
            role = 'favorites_or_contact_surface'
        elif sid in (4, 5, 6, 7):
            role = 'auxiliary_discovery_surface'
        else:
            role = 'long_tail_surface'
        sources_out[sid_s] = {'role': role, 'empirical': sp}

    (tax_dir / 'categories_53_decoded.json').write_text(json.dumps(cats_out, indent=2, ensure_ascii=False))
    (tax_dir / 'events_10_decoded.json').write_text(json.dumps(events_out, indent=2, ensure_ascii=False))
    (tax_dir / 'sources_30_decoded.json').write_text(json.dumps(sources_out, indent=2, ensure_ascii=False))

    emp = np.load(tax_dir / 'taxonomy_empirical.npz')
    Cos = emp['Cos_cat']
    within_v, cross_v = [], []
    for i in range(2, 54):
        for j in range(i + 1, 54):
            if CATEGORIES_53[i]['vertical'] == CATEGORIES_53[j]['vertical']:
                within_v.append(float(Cos[i, j]))
            else:
                cross_v.append(float(Cos[i, j]))
    audit = {
        'n_categories_decoded': 53,
        'n_active_categories': 52,
        'n_exact_confidence': sum(1 for v in CATEGORIES_53.values() if v['confidence'] == 'exact'),
        'within_vertical_mean_emb_cos': round(float(np.mean(within_v)), 4),
        'cross_vertical_mean_emb_cos': round(float(np.mean(cross_v)), 4),
        'vertical_coherence_gap': round(float(np.mean(within_v) - np.mean(cross_v)), 4),
        'deep_event_types': [k for k, v in EVENTS_10.items() if v['is_deep']],
    }
    (tax_dir / 'm2_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    log(f'Module 2 finalized! Audit: {audit}')
    upload_to_gdrive(tax_dir, 'taxonomy')


if __name__ == '__main__':
    main()
