//! A game UI drawn with a data-driven skin: the moon-glass look (brass
//! orrery rings holding cracked moon-glass; ink on vellum for the book)
//! over a 3D scene. The HUD idles gently: rings turn, little moons orbit
//! the portraits, motes drift up from the ability arc, the compass sways
//! and the target's arm swings like a pendulum.
//!
//! Keys: 1 to 0, - and = use abilities (or click them), Tab changes target,
//! Q and E turn, L loots a slain target, I / J / M open the inventory,
//! journal and map (again to close), N a character creation panel made of
//! the menu widgets, K switches between the two skin files
//! in `ui/`, R turns reduced motion on and off. Drag items between the bags
//! and the rings.
//!
//! `UI_SKIN_VIEW=hud|inv|jour|map|menu` opens a view at start, `UI_SKIN_FILE=ember`
//! starts with the other skin, `UI_SKIN_BACKDROP=1` shows the painting the
//! mock was drawn over instead of the 3D scene (to compare with the mock).
use engine::egui::{pos2, vec2, Align2, Color32, Rect};
use engine::prelude::*;
use engine::ui_skin::{ItemHit, Orrery};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Damage,
    Heal,
    Buff,
    Aura,
    Undead,
    Raise,
}

struct Ability {
    id: &'static str,
    name: &'static str,
    cooldown: f32,
    cast: f32,
    kind: Kind,
    value: f32,
    text: &'static str,
}

/// The Paladin kit from Solvane's data (cooldowns and cast times in seconds).
const ABILITIES: [Ability; 12] = [
    Ability {
        id: "sun_lance_smite",
        name: "Sun-Lance Smite",
        cooldown: 4.0,
        cast: 0.0,
        kind: Kind::Damage,
        value: 0.11,
        text: "140% weapon damage plus holy fire.",
    },
    Ability {
        id: "flash_of_dawn",
        name: "Flash of Dawn",
        cooldown: 10.0,
        cast: 0.8,
        kind: Kind::Damage,
        value: 0.06,
        text: "Light that stuns and interrupts.",
    },
    Ability {
        id: "hearth_light_mend",
        name: "Hearth-Light Mend",
        cooldown: 4.0,
        cast: 1.5,
        kind: Kind::Heal,
        value: 0.3,
        text: "A warm heal on yourself or an ally.",
    },
    Ability {
        id: "lay_on_hands",
        name: "Lay on Hands",
        cooldown: 360.0,
        cast: 0.0,
        kind: Kind::Heal,
        value: 1.0,
        text: "Restores all health. Once in six minutes.",
    },
    Ability {
        id: "consecrated_ground",
        name: "Consecrated Ground",
        cooldown: 16.0,
        cast: 0.0,
        kind: Kind::Damage,
        value: 0.03,
        text: "Holy ground burns foes standing on it.",
    },
    Ability {
        id: "oath_keepers_aegis",
        name: "Oath-Keeper's Aegis",
        cooldown: 0.0,
        cast: 1.5,
        kind: Kind::Aura,
        value: 0.0,
        text: "Aura: the party takes less damage.",
    },
    Ability {
        id: "ward_of_courage",
        name: "Ward of Courage",
        cooldown: 45.0,
        cast: 0.0,
        kind: Kind::Buff,
        value: 45.0,
        text: "Absorbs damage; fear cannot hold you.",
    },
    Ability {
        id: "judgment_of_vaelor",
        name: "Judgment of Vaelor",
        cooldown: 14.0,
        cast: 0.0,
        kind: Kind::Damage,
        value: 0.16,
        text: "A hammer of judgment.",
    },
    Ability {
        id: "slay_undead",
        name: "Slay Undead",
        cooldown: 18.0,
        cast: 0.0,
        kind: Kind::Undead,
        value: 0.0,
        text: "Great damage, but only to the undead.",
    },
    Ability {
        id: "wave_of_aurelia",
        name: "Wave of Aurelia",
        cooldown: 18.0,
        cast: 1.8,
        kind: Kind::Heal,
        value: 0.4,
        text: "Heals the whole party.",
    },
    Ability {
        id: "oath_of_revival",
        name: "Oath of Revival",
        cooldown: 60.0,
        cast: 3.5,
        kind: Kind::Raise,
        value: 0.0,
        text: "Raises a fallen ally.",
    },
    Ability {
        id: "avatar_of_first_light",
        name: "Avatar of First Light",
        cooldown: 120.0,
        cast: 0.0,
        kind: Kind::Buff,
        value: 20.0,
        text: "For 20 s you shine: more damage and healing.",
    },
];
const KEYS: [&str; 12] = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-", "="];
const ICONS: [&str; 12] = [
    "img/ab_sun_lance_smite.webp",
    "img/ab_flash_of_dawn.webp",
    "img/ab_hearth_light_mend.webp",
    "img/ab_lay_on_hands.webp",
    "img/ab_consecrated_ground.webp",
    "img/ab_oath_keepers_aegis.webp",
    "img/ab_ward_of_courage.webp",
    "img/ab_judgment_of_vaelor.webp",
    "img/ab_slay_undead.webp",
    "img/ab_wave_of_aurelia.webp",
    "img/ab_oath_of_revival.webp",
    "img/ab_avatar_of_first_light.webp",
];

struct Mob {
    name: &'static str,
    level: i32,
    casts: Option<&'static str>,
}
const MOBS: [Mob; 3] = [
    Mob {
        name: "Gnoll Skirmisher",
        level: 15,
        casts: None,
    },
    Mob {
        name: "Gnoll Hexer",
        level: 14,
        casts: Some("Hex of Rot"),
    },
    Mob {
        name: "Gnoll Packmaster",
        level: 17,
        casts: None,
    },
];
const PLAYER_LEVEL: i32 = 14;

/// How dangerous a level looks (the "con" colour).
fn con(level: i32) -> Color32 {
    match level - PLAYER_LEVEL {
        d if d >= 3 => Color32::from_rgb(0xe4, 0x48, 0x3e),
        d if d >= 1 => Color32::from_rgb(0xf0, 0xd3, 0x5a),
        0 => Color32::from_rgb(0xf2, 0xf2, 0xf2),
        d if d >= -2 => Color32::from_rgb(0x6f, 0xa8, 0xff),
        _ => Color32::from_rgb(0x7f, 0xd1, 0x7a),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Rarity {
    Common,
    Uncommon,
    Rare,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    Head,
    Neck,
    Shoulders,
    Cloak,
    Chest,
    Wrists,
    Hands,
    Waist,
    Legs,
    Feet,
    Ring,
    Ring2,
    Trinket,
    Main,
    Off,
    Ranged,
}
const SLOTS: [(Slot, &str); 16] = [
    (Slot::Head, "Head"),
    (Slot::Neck, "Neck"),
    (Slot::Shoulders, "Shoulders"),
    (Slot::Cloak, "Cloak"),
    (Slot::Chest, "Chest"),
    (Slot::Wrists, "Wrists"),
    (Slot::Hands, "Hands"),
    (Slot::Waist, "Waist"),
    (Slot::Legs, "Legs"),
    (Slot::Feet, "Feet"),
    (Slot::Ring, "Ring"),
    (Slot::Ring2, "Ring"),
    (Slot::Trinket, "Trinket"),
    (Slot::Main, "Main hand"),
    (Slot::Off, "Off hand"),
    (Slot::Ranged, "Ranged"),
];

#[derive(Clone, Copy)]
struct Item {
    image: &'static str,
    name: &'static str,
    rarity: Rarity,
    slot: Option<Slot>,
    stats: &'static [(&'static str, f32)],
    note: &'static str,
    stacks: bool,
}

const fn item(
    image: &'static str,
    name: &'static str,
    rarity: Rarity,
    slot: Option<Slot>,
    stats: &'static [(&'static str, f32)],
    note: &'static str,
    stacks: bool,
) -> Item {
    Item {
        image,
        name,
        rarity,
        slot,
        stats,
        note,
        stacks,
    }
}
const HELM: Item = item(
    "img/it_helm.webp",
    "Frontier Iron Helm",
    Rarity::Common,
    Some(Slot::Head),
    &[("Armour", 14.0), ("Endurance", 2.0)],
    "",
    false,
);
const SWORD: Item = item(
    "img/it_sword.webp",
    "Frontier Iron Longsword",
    Rarity::Common,
    Some(Slot::Main),
    &[("Weapon DPS", 14.1), ("Strength", 4.0)],
    "Delay 2.6 · slash",
    false,
);
const SHIELD: Item = item(
    "img/it_shield.webp",
    "Pinewood Round Shield",
    Rarity::Common,
    Some(Slot::Off),
    &[("Armour", 22.0), ("Endurance", 3.0)],
    "",
    false,
);
const BOOTS: Item = item(
    "img/it_boots.webp",
    "Boiled Hide Boots",
    Rarity::Common,
    Some(Slot::Feet),
    &[("Armour", 7.0), ("Agility", 2.0)],
    "",
    false,
);
const GLOVES: Item = item(
    "img/it_gloves.webp",
    "Riveted Mail Gauntlets",
    Rarity::Uncommon,
    Some(Slot::Hands),
    &[("Armour", 11.0), ("Strength", 3.0), ("Endurance", 2.0)],
    "",
    false,
);
const RING: Item = item(
    "img/it_ring.webp",
    "Moonstone Band",
    Rarity::Rare,
    Some(Slot::Ring),
    &[("Wisdom", 5.0), ("Endurance", 3.0)],
    "",
    false,
);
const MACE: Item = item(
    "img/it_mace.webp",
    "Veridian Steel Mace",
    Rarity::Uncommon,
    Some(Slot::Main),
    &[("Weapon DPS", 16.3), ("Strength", 5.0), ("Wisdom", 2.0)],
    "Delay 2.8 · blunt · +20% vs skeletons",
    false,
);
const AMULET: Item = item(
    "img/it_amulet.webp",
    "Bronze Crescent",
    Rarity::Uncommon,
    Some(Slot::Neck),
    &[("Wisdom", 3.0), ("Endurance", 2.0)],
    "",
    false,
);
const POTION_RED: Item = item(
    "img/it_potion_red.webp",
    "Hearth Draught",
    Rarity::Common,
    None,
    &[],
    "Restores 30% health",
    true,
);
const POTION_BLUE: Item = item(
    "img/it_potion_blue.webp",
    "Loom Tonic",
    Rarity::Common,
    None,
    &[],
    "Restores 30% mana",
    true,
);
const SCROLL: Item = item(
    "img/it_scroll.webp",
    "Warden Holt's Letter",
    Rarity::Common,
    None,
    &[],
    "Quest item",
    false,
);
const ORE: Item = item(
    "img/it_ore.webp",
    "Frontier Iron Ore",
    Rarity::Common,
    None,
    &[],
    "Material",
    true,
);
const BREAD: Item = item(
    "img/it_bread.webp",
    "Hearth Bread",
    Rarity::Common,
    None,
    &[],
    "Well fed for 15 minutes",
    true,
);
const TUSK: Item = item(
    "img/it_tusk.webp",
    "Gnoll Tusk",
    Rarity::Common,
    None,
    &[],
    "Trophy. Valenport pays 4 silver.",
    true,
);

fn rarity_color(r: Rarity) -> Option<Color32> {
    match r {
        Rarity::Common => None,
        Rarity::Uncommon => Some(Color32::from_rgb(0x4f, 0x9a, 0x4a)),
        Rarity::Rare => Some(Color32::from_rgb(0x4f, 0x7a, 0xd1)),
    }
}
fn rarity_text(r: Rarity) -> Color32 {
    match r {
        Rarity::Common => Color32::from_rgb(0xe8, 0xe8, 0xe8),
        Rarity::Uncommon => Color32::from_rgb(0x7f, 0xd1, 0x7a),
        Rarity::Rare => Color32::from_rgb(0x6f, 0xa8, 0xff),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum View {
    Hud,
    Inventory,
    Journal,
    Map,
    /// Menu widgets: a character creation panel (N).
    Menu,
}

/// The creation panel's choices (View::Menu).
struct NewHero {
    people: usize,
    body: usize,
    height: f32,
    jaw: f32,
    hair: usize,
    eyes: usize,
    name: String,
}

struct Game {
    hp: f32,
    mp: f32,
    zeal: usize,
    gcd: f32,
    cooldowns: [f32; 12],
    cast: Option<(usize, f32)>,
    target: usize,
    mob_hp: [f32; 3],
    mob_dead: [bool; 3],
    mob_cast: [f32; 3],
    party_hp: [f32; 3],
    yaw: f32,
    xp: f32,
    log: Vec<(String, &'static str)>,
    toast: Option<(String, f32)>,
    view: View,
    loot: Option<usize>,
    buffs: Vec<(&'static str, Option<f32>, f32, bool)>,
    equipped: [Option<Item>; 16],
    bag: [Option<(Item, u32)>; 24],
    skin_file: usize,
    backdrop: bool,
    hero: NewHero,
}

impl Game {
    fn new() -> Game {
        let mut equipped = [None; 16];
        equipped[0] = Some(HELM);
        equipped[13] = Some(SWORD);
        equipped[14] = Some(SHIELD);
        equipped[9] = Some(BOOTS);
        equipped[6] = Some(GLOVES);
        equipped[10] = Some(RING);
        let mut bag = [None; 24];
        for (i, (it, n)) in [
            (MACE, 1),
            (AMULET, 1),
            (POTION_RED, 5),
            (POTION_BLUE, 3),
            (SCROLL, 1),
            (ORE, 12),
            (BREAD, 4),
            (TUSK, 2),
        ]
        .into_iter()
        .enumerate()
        {
            bag[i] = Some((it, n));
        }
        let view = match std::env::var("UI_SKIN_VIEW").as_deref() {
            Ok("inv") => View::Inventory,
            Ok("jour") => View::Journal,
            Ok("map") => View::Map,
            Ok("menu") => View::Menu,
            _ => View::Hud,
        };
        let mut cooldowns = [0.0; 12];
        // A fight already under way: some sockets still frosted over.
        cooldowns[1] = 6.5;
        cooldowns[3] = 214.0;
        cooldowns[6] = 31.0;
        cooldowns[11] = 77.0;
        Game {
            hp: 0.82,
            mp: 0.9,
            zeal: 2,
            gcd: 0.0,
            cooldowns,
            cast: None,
            target: 0,
            mob_hp: [1.0; 3],
            mob_dead: [false; 3],
            mob_cast: [0.0; 3],
            party_hp: [0.95, 0.74, 0.22],
            yaw: 0.0,
            xp: 0.62,
            log: vec![
                ("You bind your soul to the campfire.".into(), "gold"),
                (
                    "Gnoll Skirmisher looks at you menacingly.".into(),
                    "text_body",
                ),
            ],
            toast: None,
            view,
            loot: None,
            buffs: vec![
                ("img/ab_oath_keepers_aegis.webp", None, 1.0, true),
                ("img/ab_ward_of_courage.webp", Some(360.0), 360.0, true),
                ("img/it_bread.webp", Some(720.0), 900.0, false),
            ],
            equipped,
            bag,
            skin_file: usize::from(std::env::var("UI_SKIN_FILE").is_ok_and(|v| v == "ember")),
            backdrop: std::env::var("UI_SKIN_BACKDROP").is_ok_and(|v| v == "1"),
            hero: NewHero {
                people: 2,
                body: 0,
                height: 1.35,
                jaw: 0.2,
                hair: 1,
                eyes: 0,
                name: "Ysolde".into(),
            },
        }
    }

    fn say(&mut self, text: impl Into<String>, color: &'static str) {
        self.log.push((text.into(), color));
        if self.log.len() > 7 {
            self.log.remove(0);
        }
    }

    fn toast(&mut self, text: &str, now: f32) {
        self.toast = Some((text.to_string(), now));
    }

    fn use_ability(&mut self, i: usize, now: f32) {
        let a = &ABILITIES[i];
        if self.cast.is_some() {
            return self.toast("You are already casting", now);
        }
        if self.cooldowns[i] > 0.0 || (self.gcd > 0.0 && a.cooldown < 300.0) {
            return self.toast("Not ready yet", now);
        }
        let t = self.target;
        match a.kind {
            Kind::Damage if self.mob_dead[t] => return self.toast("Your target is dead", now),
            Kind::Undead => return self.toast("Target is not undead", now),
            Kind::Raise => return self.toast("No fallen ally to raise", now),
            _ => {}
        }
        self.gcd = 1.0;
        if a.cast > 0.0 {
            self.cast = Some((i, 0.0));
        } else {
            self.finish(i, now);
        }
    }

    fn finish(&mut self, i: usize, now: f32) {
        let a = &ABILITIES[i];
        self.cooldowns[i] = a.cooldown;
        let t = self.target;
        match a.kind {
            Kind::Damage => {
                self.mob_hp[t] -= a.value;
                self.say(
                    format!(
                        "Your {} hits {} for {}.",
                        a.name,
                        MOBS[t].name,
                        (a.value * 1460.0) as i32
                    ),
                    "hit",
                );
                if a.id == "flash_of_dawn" && self.mob_cast[t] > 0.0 {
                    self.mob_cast[t] = 0.0;
                    self.say(
                        format!(
                            "{}'s {} is interrupted.",
                            MOBS[t].name,
                            MOBS[t].casts.unwrap_or("spell")
                        ),
                        "gold",
                    );
                }
                self.zeal = (self.zeal + 1).min(5);
                if self.mob_hp[t] <= 0.0 {
                    self.mob_hp[t] = 0.0;
                    self.mob_dead[t] = true;
                    self.mob_cast[t] = 0.0;
                    self.loot = Some(t);
                    self.xp = (self.xp + 0.07) % 1.0;
                    self.say(format!("You have slain {}.", MOBS[t].name), "gold");
                    self.toast("Press L to loot", now);
                }
            }
            Kind::Heal => {
                self.hp = (self.hp + a.value).min(1.0);
                if a.id == "wave_of_aurelia" {
                    for h in &mut self.party_hp {
                        *h = (*h + a.value).min(1.0);
                    }
                }
                self.say(
                    format!("{} heals for {}.", a.name, (a.value * 1830.0) as i32),
                    "good",
                );
            }
            Kind::Buff => {
                self.buffs.retain(|b| b.0 != ICONS[i]);
                self.buffs.push((ICONS[i], Some(a.value), a.value, true));
                self.say(format!("You gain {}.", a.name), "gold");
            }
            Kind::Aura => self.toast("The aegis already surrounds you", now),
            _ => {}
        }
        self.mp = (self.mp - 0.04).max(0.0);
    }

    fn update(&mut self, dt: f32, now: f32) {
        self.gcd = (self.gcd - dt).max(0.0);
        for c in &mut self.cooldowns {
            *c = (*c - dt).max(0.0);
        }
        if let Some((i, t)) = self.cast {
            let t = t + dt;
            if t >= ABILITIES[i].cast {
                self.cast = None;
                self.finish(i, now);
            } else {
                self.cast = Some((i, t));
            }
        }
        // The hexer keeps trying its hex.
        if !self.mob_dead[1] {
            self.mob_cast[1] += dt;
            if self.mob_cast[1] > 7.5 {
                self.mob_cast[1] = 0.0;
                self.hp = (self.hp - 0.12).max(0.06);
                self.say("Hex of Rot withers you.", "hit");
            }
        }
        for b in &mut self.buffs {
            if let Some(l) = &mut b.1 {
                *l -= dt;
            }
        }
        self.buffs.retain(|b| b.1.is_none_or(|l| l > 0.0));
        self.mp = (self.mp + dt * 0.004).min(1.0);
        for (j, h) in self.party_hp.iter_mut().enumerate() {
            *h = (*h + (now * 0.7 + j as f32 * 2.0).sin() * dt * 0.02).clamp(0.12, 1.0);
        }
        if let Some((_, at)) = &self.toast {
            if now - at > 2.0 {
                self.toast = None;
            }
        }
    }

    fn equip_slot(&self, s: Slot) -> usize {
        SLOTS.iter().position(|x| x.0 == s).unwrap_or(0)
    }

    /// Whether `item` may go into equipment slot `i`.
    fn fits(item: &Item, i: usize) -> bool {
        match item.slot {
            Some(Slot::Ring) => matches!(SLOTS[i].0, Slot::Ring | Slot::Ring2),
            Some(s) => SLOTS[i].0 == s,
            None => false,
        }
    }

    /// Drag and drop: keys below 100 are equipment slots, 100+ bag cells.
    fn item_at(&self, key: u64) -> Option<Item> {
        if key < 100 {
            self.equipped[key as usize]
        } else {
            self.bag[(key - 100) as usize].map(|b| b.0)
        }
    }

    fn drop(&mut self, from: u64, to: u64) {
        let Some(it) = self.item_at(from) else { return };
        if to < 100 {
            let ti = to as usize;
            if !Self::fits(&it, ti) {
                return;
            }
            let old = self.equipped[ti];
            if from >= 100 {
                self.bag[(from - 100) as usize] = old.map(|o| (o, 1));
            } else {
                let fi = from as usize;
                self.equipped[fi] = old.filter(|o| Self::fits(o, fi));
            }
            self.equipped[ti] = Some(it);
            self.say(format!("You equip {}.", it.name), "gold");
        } else {
            let ti = (to - 100) as usize;
            let cur = self.bag[ti];
            if from >= 100 {
                let fi = (from - 100) as usize;
                self.bag.swap(fi, ti);
            } else {
                let fi = from as usize;
                if let Some((c, _)) = cur {
                    if !Self::fits(&c, fi) {
                        return;
                    }
                }
                self.bag[ti] = Some((it, 1));
                self.equipped[fi] = cur.map(|c| c.0);
                self.say(format!("You take off {}.", it.name), "text_body");
            }
        }
    }

    fn stats(&self) -> [(&'static str, f32); 6] {
        let mut s = [
            ("Strength", 12.0),
            ("Endurance", 14.0),
            ("Agility", 10.0),
            ("Wisdom", 13.0),
            ("Armour", 58.0),
            ("Weapon DPS", 0.0),
        ];
        for it in self.equipped.iter().flatten() {
            for (k, v) in it.stats {
                if let Some(e) = s.iter_mut().find(|e| e.0 == *k) {
                    e.1 += v;
                }
            }
        }
        s
    }
}

fn item_tip(
    it: &Item,
    worn: Option<&Item>,
    lines: &mut Vec<String>,
    styles: &mut Vec<&'static str>,
) {
    lines.clear();
    styles.clear();
    let mut q = match it.rarity {
        Rarity::Common => "Common".to_string(),
        Rarity::Uncommon => "Uncommon".into(),
        Rarity::Rare => "Rare".into(),
    };
    if let Some(s) = it.slot {
        q += &format!(
            " · {}",
            SLOTS.iter().find(|x| x.0 == s).map(|x| x.1).unwrap_or("")
        );
    }
    if !it.note.is_empty() {
        q += &format!(" · {}", it.note);
    }
    lines.push(q);
    styles.push("quiet");
    for (k, v) in it.stats {
        lines.push(match *k {
            "Weapon DPS" => format!("{v} damage per second"),
            "Armour" => format!("{v} armour"),
            _ => format!("+{v} {k}"),
        });
        styles.push("tip");
    }
    if let Some(w) = worn {
        if w.name != it.name {
            lines.push("Compared with what you wear:".into());
            styles.push("quiet");
            let mut keys: Vec<&str> = w.stats.iter().chain(it.stats).map(|s| s.0).collect();
            keys.dedup();
            for k in keys {
                let a = w.stats.iter().find(|s| s.0 == k).map_or(0.0, |s| s.1);
                let b = it.stats.iter().find(|s| s.0 == k).map_or(0.0, |s| s.1);
                let d = b - a;
                if d.abs() > 0.01 {
                    lines.push(format!("{}{:.1} {k}", if d > 0.0 { "+" } else { "" }, d));
                    styles.push(if d > 0.0 { "good" } else { "bad" });
                }
            }
        }
    }
}

fn main() -> EngineResult<()> {
    let files = ["ui/moon_glass.json", "ui/ember.json"];
    let mut skins = [UiSkin::load(files[0])?, UiSkin::load(files[1])?];
    let mut game = Game::new();
    let mut last_time = 0.0f32;
    let mut eye = Vec3::ZERO;
    let mut tip_lines: Vec<String> = vec![];
    let mut tip_styles: Vec<&'static str> = vec![];
    let settings = Settings::default()
        .window(1600, 900)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("ui_skin", settings, move |world, frame| {
        if frame.first {
            // The scene behind the HUD: late afternoon over rolling downs,
            // a ring of standing stones, the broken moon in the sky.
            let rules = TerrainRules {
                base_height: 0.0,
                hill_height: 9.0,
                hill_scale: 0.01,
                lake_threshold: 2.0,
                water_level: -50.0,
                ..demo_terrain_rules()
            };
            let ground = HeightField::new(rules.clone());
            world.set_proc_terrain(ProcTerrain::gpu_clipmap(rules, ClipmapConfig::default()));
            world.set_physical_sky(Some(PhysicalSky::at_hour(17.2)));
            world.set_moons(vec![MoonSpec::new(2.4, 29.5, 0.62)
                .cracked(0.7)
                .debris(0.8, 7.0)])?;
            for i in 0..9 {
                let a = i as f32 * 0.7;
                let (x, z) = (a.cos() * 9.0, a.sin() * 9.0 + 26.0);
                world.spawn(Mesh::box_at(
                    Vec3::new(x, ground.height_at(x, z) + 2.0, z),
                    Vec3::new(1.2, 4.0 + (i % 3) as f32 * 1.4, 1.0),
                    rgb(150, 148, 140),
                )?);
            }
            eye = Vec3::new(0.0, ground.height_at(0.0, 0.0) + 2.6, 0.0);
        }
        world.look_first_person(eye, 8.0 + game.yaw, -3.0);
        let now = frame.time;
        let dt = (now - last_time).clamp(0.0, 0.1);
        last_time = now;

        // ---- the game's own rules (a tiny stand-in fight) ----
        let input = &frame.input;
        if input.pressed(Key::I) {
            game.view = if game.view == View::Inventory {
                View::Hud
            } else {
                View::Inventory
            };
        }
        if input.pressed(Key::J) {
            game.view = if game.view == View::Journal {
                View::Hud
            } else {
                View::Journal
            };
        }
        if input.pressed(Key::M) {
            game.view = if game.view == View::Map {
                View::Hud
            } else {
                View::Map
            };
        }
        if input.pressed(Key::N) {
            game.view = if game.view == View::Menu {
                View::Hud
            } else {
                View::Menu
            };
        }
        if input.pressed(Key::K) {
            game.skin_file = 1 - game.skin_file;
        }
        if input.pressed(Key::R) {
            for s in &mut skins {
                let on = !s.reduced_motion();
                s.set_reduced_motion(on);
            }
        }
        if input.pressed(Key::Tab) {
            game.target = (game.target + 1) % MOBS.len();
        }
        if input.down(Key::Q) {
            game.yaw -= 60.0 * dt;
        }
        if input.down(Key::E) {
            game.yaw += 60.0 * dt;
        }
        let ability_keys = [
            Key::Digit1,
            Key::Digit2,
            Key::Digit3,
            Key::Digit4,
            Key::Digit5,
            Key::Digit6,
            Key::Digit7,
            Key::Digit8,
            Key::Digit9,
            Key::Digit0,
            Key::Minus,
            Key::Plus,
        ];
        if game.view == View::Hud {
            for (i, k) in ability_keys.iter().enumerate() {
                if input.pressed(*k) {
                    game.use_ability(i, now);
                }
            }
        }
        if input.pressed(Key::L) {
            match game.loot.take() {
                Some(_) => {
                    let stack = game
                        .bag
                        .iter_mut()
                        .flatten()
                        .find(|b| b.0.stacks && b.0.name == TUSK.name);
                    match stack {
                        Some(b) => b.1 += 1,
                        None => {
                            if let Some(free) = game.bag.iter().position(|b| b.is_none()) {
                                game.bag[free] = Some((TUSK, 1));
                            }
                        }
                    }
                    game.say("You loot Gnoll Tusk.", "good");
                }
                None => game.toast("Nothing to loot", now),
            }
        }
        // A short demo for a verify run: smite at once, then a heal cast.
        if (0.15..0.15 + dt).contains(&now) || (now >= 0.15 && now - dt < 0.15) {
            game.use_ability(0, now);
        }
        if now >= 1.2 && now - dt < 1.2 {
            game.gcd = 0.0;
            game.use_ability(2, now);
        }
        game.update(dt, now);

        // ---- the skinned UI ----
        let skin = &skins[game.skin_file];
        let ui = frame.ui.skin(skin, now).design_height(900.0);
        let w = ui.size().x;
        let cx = w * 0.5;
        if game.backdrop {
            ui.picture(
                Rect::from_min_size(pos2(0.0, 0.0), ui.size()),
                "img/scene.webp",
                1.0,
            );
        }
        ui.vignette(0.9);

        // Player and party.
        ui.portrait(
            "me",
            pos2(118.0, 118.0),
            &Portrait {
                image: Some("img/po_player.webp"),
                radius: 58.0,
                health: game.hp,
                power: Some(game.mp),
                name: "Ysolde",
                subtitle: "Paladin · level 14",
                threat: false,
                label: LabelSide::Below,
            },
        );
        ui.pips(pos2(118.0, 262.0), 5, game.zeal);
        // Recovery beside each crescent: health quick (a song on top),
        // mana slow while the pool is low.
        ui.rate_chevrons(
            "hp-rate",
            pos2(20.0, 112.0),
            &RateChevrons {
                color: "health",
                level: 1.6,
                count: 3,
                boosted: false,
                idle: false,
            },
        );
        ui.rate_chevrons(
            "mp-rate",
            pos2(216.0, 104.0),
            &RateChevrons {
                color: "power",
                level: 0.05 + 0.95 * game.mp * game.mp,
                count: 3,
                boosted: false,
                idle: false,
            },
        );
        let party = [
            ("Brannoc", "Cleric 14", "img/po_dwarf.webp", 0.7),
            ("Aelith", "Ranger 13", "img/po_elf.webp", 0.5),
            ("Imani", "Wizard 14", "img/po_mage.webp", 0.4),
        ];
        for (i, (name, sub, img, mp)) in party.iter().enumerate() {
            ui.portrait(
                ("party", i),
                pos2(80.0, 330.0 + i as f32 * 130.0),
                &Portrait {
                    image: Some(img),
                    radius: 30.0,
                    health: game.party_hp[i],
                    power: Some(*mp),
                    name,
                    subtitle: sub,
                    threat: i == 1 && !game.mob_dead[game.target],
                    label: LabelSide::Right,
                },
            );
        }

        // Compass and target.
        let marks = [
            CompassMark {
                bearing: 0.0,
                label: "N",
                icon: CompassIcon::None,
            },
            CompassMark {
                bearing: 90.0,
                label: "E",
                icon: CompassIcon::None,
            },
            CompassMark {
                bearing: 180.0,
                label: "S",
                icon: CompassIcon::None,
            },
            CompassMark {
                bearing: 270.0,
                label: "W",
                icon: CompassIcon::None,
            },
            CompassMark {
                bearing: 205.0 - 180.0 + 60.0,
                label: "",
                icon: CompassIcon::Flame,
            },
        ];
        ui.compass(pos2(cx, 58.0), 150.0, game.yaw, &marks);
        let t = game.target;
        let mob = &MOBS[t];
        let subtitle = if game.mob_dead[t] {
            "Slain".to_string()
        } else {
            format!("level {} · gnoll", mob.level)
        };
        let target_hit = ui.target(
            "target",
            pos2(cx, 160.0),
            &Target {
                name: mob.name,
                name_color: Some(con(mob.level)),
                // The colour is the level; the second gnoll is a veteran.
                name_look: if t == 1 {
                    NameLook::PLAIN
                        .scale(1.1)
                        .bold(true)
                        .edge(rgb(201, 210, 220), 1.4)
                } else {
                    NameLook::PLAIN
                },
                subtitle: &subtitle,
                image: Some("img/po_gnoll.webp"),
                health: game.mob_hp[t],
                cast: match (mob.casts, game.mob_cast[t]) {
                    (Some(c), p) if p > 5.0 => Some((c, (p - 5.0) / 2.5)),
                    _ => None,
                },
                target_of_target: (!game.mob_dead[t]).then_some("Ysolde"),
                astrolabe: Some([0.0, 52.0, -52.0][t]),
                toward_deg: Some([0.0, 52.0, -52.0][t] * 2.0),
                dead: game.mob_dead[t],
            },
        );
        if target_hit.clicked {
            game.target = (game.target + 1) % MOBS.len();
        }

        // Buffs, top right.
        let buffs: Vec<Buff> = game
            .buffs
            .iter()
            .map(|b| Buff {
                image: b.0,
                left: b.1,
                total: b.2,
                warm: b.3,
                label: None,
            })
            .collect();
        ui.buffs(
            "buffs",
            ui.at(Anchor::TopRight, vec2(250.0, 52.0)),
            72.0,
            &buffs,
        );

        // The ability arc.
        let slots: Vec<AbilitySlot> = (0..12)
            .map(|i| AbilitySlot {
                image: Some(ICONS[i]),
                key: KEYS[i],
                cooldown_left: game.cooldowns[i],
                cooldown_total: ABILITIES[i].cooldown,
                usable: true,
                pressed: game.view == View::Hud && input.down(ability_keys[i]),
                // One on/off power that is on, to show the lit socket.
                active: i == 2,
            })
            .collect();
        let cast = game
            .cast
            .map(|(i, t)| (ABILITIES[i].name, t / ABILITIES[i].cast));
        let bar = ui.hotbar(
            "abilities",
            &Hotbar {
                center: pos2(cx, 2280.0),
                radius: 1500.0,
                spread_deg: 15.2,
                slots: &slots,
                gcd: game.gcd,
                cast,
            },
        );
        if let (Some(i), View::Hud) = (bar.clicked, game.view) {
            game.use_ability(i, now);
        }
        ui.notched_bar(
            Rect::from_min_size(pos2(cx - 260.0, 884.0), vec2(520.0, 6.0)),
            game.xp,
            10,
        );
        // The menu bar: one button per window, between the portrait and
        // the compass, its key under it and in the tooltip.
        let windows = [
            (View::Inventory, Glyph::Bag, "Inventory", "I"),
            (
                View::Journal,
                Glyph::Image("img/it_scroll.webp"),
                "Journal",
                "J",
            ),
            (View::Map, Glyph::Image("img/it_amulet.webp"), "Map", "M"),
            (View::Menu, Glyph::Text("N"), "New character", "N"),
        ];
        let icons: Vec<MenuIcon> = windows
            .iter()
            .map(|(v, glyph, name, key)| MenuIcon {
                glyph: *glyph,
                name,
                key,
                open: game.view == *v,
            })
            .collect();
        let layout = MenuBarLayout::fit(icons.len(), 230.0, cx - 170.0, 30.0, 17.0);
        if let Some(i) = ui.menu_bar("menu_bar", &layout, &icons).clicked {
            let v = windows[i].0;
            game.view = if game.view == v { View::Hud } else { v };
        }
        let bag_btn = ui.round_button(
            "bags",
            ui.at(Anchor::BottomRight, vec2(80.0, 80.0)),
            44.0,
            Glyph::Bag,
            "Bags  I",
        );
        if bag_btn.clicked {
            game.view = if game.view == View::Inventory {
                View::Hud
            } else {
                View::Inventory
            };
        }
        let log: Vec<(&str, &str)> = game.log.iter().map(|(t, c)| (t.as_str(), *c)).collect();
        ui.log(
            Rect::from_min_size(pos2(24.0, 900.0 - 24.0 - 132.0), vec2(330.0, 132.0)),
            &log,
        );
        if let Some((text, at)) = &game.toast {
            ui.toast(pos2(cx, 330.0), text, now - at);
        }
        if let (Some(i), View::Hud) = (bar.hovered, game.view) {
            let a = &ABILITIES[i];
            let q = format!(
                "{} · {}",
                if a.cast > 0.0 {
                    format!("{} s cast", a.cast)
                } else {
                    "Instant".into()
                },
                if a.cooldown > 0.0 {
                    format!("{} s cooldown", a.cooldown)
                } else {
                    "no cooldown".into()
                }
            );
            ui.tooltip(
                ("ability", i),
                bar.hovered_at + vec2(-115.0, -200.0),
                &Tooltip {
                    title: a.name,
                    title_color: None,
                    lines: &[(&q, "quiet"), (a.text, "tip")],
                    width: 260.0,
                },
            );
        }

        // ---- panels ----
        let mut close = false;
        match game.view {
            View::Hud => {}
            View::Inventory => {
                ui.dim(1.0);
                ui.block("inv", Rect::from_min_size(pos2(0.0, 0.0), ui.size()));
                let orr: Orrery = ui.orrery("orrery", pos2(460.0, 450.0), 232.0, 340.0);
                ui.image_oval(
                    Rect::from_min_size(pos2(320.0, 240.0), vec2(280.0, 420.0)),
                    "img/doll.webp",
                );
                let dragging = ui.dragging().and_then(|k| game.item_at(k));
                let mut drop: Option<(u64, u64)> = None;
                let mut tip: Option<(Item, engine::egui::Pos2)> = None;
                for (i, (slot, label)) in SLOTS.iter().enumerate() {
                    let outer = i >= 10;
                    let deg = if outer {
                        [250.0, 270.0, 290.0, 70.0, 90.0, 110.0][i - 10]
                    } else {
                        i as f32 * 36.0
                    };
                    let at = orr.on_ring(outer, deg);
                    let it = game.equipped[i];
                    let hit: ItemHit = ui.hex_slot(
                        ("eq", i),
                        i as u64,
                        at,
                        vec2(72.0, 64.0),
                        &SlotView {
                            image: it.map(|x| x.image),
                            label,
                            count: 0,
                            rarity: None,
                            accepts: dragging.is_some_and(|d| Game::fits(&d, i)),
                        },
                    );
                    let _ = slot;
                    if let Some(from) = hit.dropped_from {
                        drop = Some((from, i as u64));
                    }
                    if hit.hovered {
                        if let Some(it) = it {
                            tip = Some((it, at + vec2(44.0, -30.0)));
                        }
                    }
                }
                let panel = Rect::from_min_size(pos2(900.0, 110.0), vec2(620.0, 566.0));
                ui.glass_panel(panel, [6.0, 40.0, 6.0, 6.0]);
                ui.label(
                    pos2(926.0, 128.0),
                    Align2::LEFT_TOP,
                    "Satchel and bags",
                    "title",
                );
                let carry = 60.0 + 0.5 * game.stats()[0].1;
                let weight = 38.0 + game.bag.iter().flatten().count() as f32 * 0.8;
                ui.label(
                    pos2(926.0, 170.0),
                    Align2::LEFT_TOP,
                    &format!("Weight {weight:.1} of {carry} stone"),
                    "quiet",
                );
                ui.label(
                    pos2(1494.0, 170.0),
                    Align2::RIGHT_TOP,
                    "3 gold · 41 silver · 12 copper",
                    "quiet",
                );
                let cell = (568.0 - 50.0) / 6.0;
                #[allow(clippy::needless_range_loop)] // `i` is the slot's number too
                for i in 0..24 {
                    let (r, c) = (i / 6, i % 6);
                    let rect = Rect::from_min_size(
                        pos2(
                            926.0 + c as f32 * (cell + 10.0),
                            200.0 + r as f32 * (cell + 10.0),
                        ),
                        vec2(cell, cell),
                    );
                    let b = game.bag[i];
                    let hit = ui.item_cell(
                        ("bag", i),
                        100 + i as u64,
                        rect,
                        &SlotView {
                            image: b.map(|x| x.0.image),
                            label: "",
                            count: b.map_or(0, |x| x.1),
                            rarity: b.and_then(|x| rarity_color(x.0.rarity)),
                            accepts: dragging.is_some(),
                        },
                    );
                    if let Some(from) = hit.dropped_from {
                        drop = Some((from, 100 + i as u64));
                    }
                    if hit.hovered {
                        if let Some((it, _)) = b {
                            tip = Some((it, rect.right_top() + vec2(8.0, 0.0)));
                        }
                    }
                }
                let sy = 200.0 + 4.0 * (cell + 10.0) + 14.0;
                ui.label(pos2(926.0, sy), Align2::LEFT_TOP, "", "stat");
                for (k, (name, v)) in game.stats().iter().enumerate() {
                    let x = 926.0 + (k % 3) as f32 * 190.0;
                    let y = sy + 12.0 + (k / 3) as f32 * 25.0;
                    let r = ui.label(pos2(x, y), Align2::LEFT_TOP, &format!("{name} "), "stat");
                    let txt = if *name == "Weapon DPS" {
                        format!("{v:.1}")
                    } else {
                        format!("{v:.0}")
                    };
                    ui.label(pos2(r.max.x, y), Align2::LEFT_TOP, &txt, "stat_value");
                }
                if let Some((from, to)) = drop {
                    game.drop(from, to);
                }
                if let Some((it, at)) = tip {
                    let worn = it.slot.and_then(|s| game.equipped[game.equip_slot(s)]);
                    item_tip(&it, worn.as_ref(), &mut tip_lines, &mut tip_styles);
                    let lines: Vec<(&str, &str)> = tip_lines
                        .iter()
                        .map(String::as_str)
                        .zip(tip_styles.iter().copied())
                        .collect();
                    ui.tooltip(
                        ("item", it.name),
                        at,
                        &Tooltip {
                            title: it.name,
                            title_color: Some(rarity_text(it.rarity)),
                            lines: &lines,
                            width: 250.0,
                        },
                    );
                }
                close = ui
                    .round_button(
                        "close",
                        ui.at(Anchor::TopRight, vec2(42.0, 38.0)),
                        22.0,
                        Glyph::Close,
                        "",
                    )
                    .clicked;
            }
            View::Journal => {
                ui.dim(1.0);
                ui.block("jour", Rect::from_min_size(pos2(0.0, 0.0), ui.size()));
                let book = ui.book(
                    "journal",
                    Rect::from_min_size(pos2(cx - 690.0, 56.0), vec2(1380.0, 790.0)),
                    true,
                );
                let l = book.left.min + vec2(56.0, 48.0);
                let pw = book.left.width() - 112.0;
                ui.ink_label(
                    &book,
                    l,
                    Align2::LEFT_TOP,
                    "The Warrens Stir",
                    "ink_title",
                    0.0,
                    0.0,
                );
                ui.ink_label(
                    &book,
                    l + vec2(0.0, 44.0),
                    Align2::LEFT_TOP,
                    "Asked of me by Warden Holt, Valenport",
                    "ink_sub",
                    0.2,
                    0.0,
                );
                let (h1, e1) = ui.ink_text(&book, l + vec2(0.0, 86.0), pw, "Gnolls of the Red Crags raid the downs by night. Holt wants to know where they gather before the harvest is lost.", "ink_body", 0.3);
                // Keywords in red ink can be clicked (a person's words in a dialogue).
                let said = ui.ink_words("jour-words", &book, l + vec2(0.0, 100.0 + h1), pw, "Follow the old [aqueduct] east past the [waypost]. Where the road turns to chalk, look for stakes hung with rags; the [warren] mouth faces the morning sun.", "ink_body", "ink_red", e1);
                let (h2, e2) = (said.height, said.end);
                let sk = Rect::from_min_size(l + vec2(0.0, 118.0 + h1 + h2), vec2(pw, 285.0));
                ui.ink_image(&book, sk, "img/sketch.webp", 1.2, 2.2);
                ui.ink_label(
                    &book,
                    pos2(sk.min.x, sk.max.y + 22.0),
                    Align2::LEFT_TOP,
                    "Hexers among them. Bring Brannoc, and stay out of the open.",
                    "ink_note",
                    e2 + 0.4,
                    -3.0,
                );
                let r = book.right.min + vec2(56.0, 48.0);
                let rw = book.right.width() - 112.0;
                ui.ink_label(
                    &book,
                    r,
                    Align2::LEFT_TOP,
                    "Field notes",
                    "ink_title",
                    0.1,
                    0.0,
                );
                ui.ink_label(
                    &book,
                    r + vec2(0.0, 44.0),
                    Align2::LEFT_TOP,
                    "Suncoast Downs, the fourth day",
                    "ink_sub",
                    0.3,
                    0.0,
                );
                let notes = [
                    "Bound at the campfire below the tower hill.",
                    "Slew three gnoll skirmishers by the aqueduct; one carried a bronze crescent.",
                    "Brannoc says the Packmaster answers only to a horn.",
                    "The barrow north of the road is sealed. Come back with a light.",
                    "Sold tusks in Valenport, 4 silver each. Bought bread.",
                ];
                let mut y = r.y + 94.0;
                let mut start = 0.5;
                for n in notes {
                    let (h, e) = ui.ink_text(&book, pos2(r.x, y), rw, n, "ink_body", start);
                    y += h + 8.0;
                    ui.ink_rule(&book, pos2(r.x, y), pos2(r.x + rw, y), e);
                    y += 9.0;
                    start = e;
                }
                close = ui
                    .round_button(
                        "close",
                        ui.at(Anchor::TopRight, vec2(42.0, 38.0)),
                        22.0,
                        Glyph::Close,
                        "",
                    )
                    .clicked;
            }
            View::Menu => {
                ui.dim(1.0);
                ui.dim(1.0);
                ui.block("menu", Rect::from_min_size(pos2(0.0, 0.0), ui.size()));
                close = new_hero(&ui, &mut game.hero);
            }
            View::Map => {
                ui.dim(1.0);
                ui.block("map", Rect::from_min_size(pos2(0.0, 0.0), ui.size()));
                let book = ui.book(
                    "map",
                    Rect::from_min_size(pos2(cx - 690.0, 56.0), vec2(1380.0, 790.0)),
                    false,
                );
                draw_map(&ui, &book);
                close = ui
                    .round_button(
                        "close",
                        ui.at(Anchor::TopRight, vec2(42.0, 38.0)),
                        22.0,
                        Glyph::Close,
                        "",
                    )
                    .clicked;
            }
        }
        if close {
            game.view = View::Hud;
        }
        drop(ui);

        world.check("hp stays in 0..1", (0.0..=1.0).contains(&game.hp));
        world.report(
            "view",
            match game.view {
                View::Hud => "hud",
                View::Inventory => "inventory",
                View::Journal => "journal",
                View::Map => "map",
                View::Menu => "menu",
            },
        );
        world.report("skin", skins[game.skin_file].name().to_string());
        Ok(())
    })
}

/// A character creation panel from the menu widgets: medallions for the
/// people, a choice for the body, sliders, swatches, a name field and buttons.
/// Returns true when it should close.
fn new_hero(ui: &SkinUi, h: &mut NewHero) -> bool {
    use engine::ui_skin::{ButtonKind, Glyph};
    const PEOPLES: [(&str, &str); 6] = [
        ("Human", "img/po_player.webp"),
        ("Elf", "img/po_elf.webp"),
        ("Dwarf", "img/po_dwarf.webp"),
        ("Mage", "img/po_mage.webp"),
        ("Gnoll", "img/po_gnoll.webp"),
        ("Halfling", ""),
    ];
    const HEIGHTS: [(f32, f32); 6] = [
        (1.55, 1.95),
        (1.7, 2.0),
        (1.25, 1.45),
        (1.55, 1.95),
        (1.8, 2.2),
        (0.95, 1.15),
    ];
    let left = Rect::from_min_size(pos2(60.0, 90.0), vec2(330.0, 700.0));
    ui.titled_panel(left, "People");
    let c = pos2(left.center().x, 330.0);
    for (i, (name, img)) in PEOPLES.iter().enumerate() {
        let a = (i as f32 / PEOPLES.len() as f32) * std::f32::consts::TAU;
        let at = c + vec2(a.sin() * 105.0, -a.cos() * 105.0);
        let glyph = if img.is_empty() {
            Glyph::Text("H")
        } else {
            Glyph::Image(img)
        };
        if ui
            .medallion(("people", i), at, 30.0, glyph, name, h.people == i, i != 3)
            .clicked
        {
            h.people = i;
            let (lo, hi) = HEIGHTS[i];
            h.height = (lo + hi) * 0.5;
        }
    }
    ui.label(
        pos2(left.center().x, 520.0),
        Align2::CENTER_TOP,
        "Body",
        "caption",
    );
    ui.choice(
        "body",
        Rect::from_min_size(pos2(left.min.x + 40.0, 544.0), vec2(250.0, 38.0)),
        &["Woman", "Man"],
        &mut h.body,
    );

    let right = Rect::from_min_size(pos2(ui.size().x - 390.0, 90.0), vec2(330.0, 700.0));
    ui.titled_panel(right, "Appearance");
    let (lo, hi) = HEIGHTS[h.people];
    let row = |y: f32| Rect::from_min_size(pos2(right.min.x + 30.0, y), vec2(270.0, 40.0));
    let ht = format!("{:.2} m", h.height);
    ui.slider("height", row(160.0), "Height", &ht, &mut h.height, lo..=hi);
    let jaw = ["Fine", "Soft", "Even", "Strong", "Heavy"]
        [((h.jaw + 1.0) * 2.0).round().clamp(0.0, 4.0) as usize];
    ui.slider("jaw", row(220.0), "Jaw", jaw, &mut h.jaw, -1.0..=1.0);
    ui.label(
        pos2(right.center().x, 290.0),
        Align2::CENTER_TOP,
        "Hair colour",
        "caption",
    );
    const HAIR: [Color32; 5] = [
        Color32::from_rgb(52, 34, 22),
        Color32::from_rgb(20, 18, 18),
        Color32::from_rgb(120, 82, 46),
        Color32::from_rgb(150, 62, 30),
        Color32::from_rgb(214, 206, 196),
    ];
    for (i, col) in HAIR.iter().enumerate() {
        let at = pos2(right.min.x + 60.0 + i as f32 * 52.0, 334.0);
        if ui.swatch(("hair", i), at, 16.0, *col, h.hair == i).clicked {
            h.hair = i;
        }
    }
    ui.label(
        pos2(right.center().x, 370.0),
        Align2::CENTER_TOP,
        "Eyes",
        "caption",
    );
    const EYES: [Color32; 4] = [
        Color32::from_rgb(90, 60, 30),
        Color32::from_rgb(70, 110, 150),
        Color32::from_rgb(80, 120, 70),
        Color32::from_rgb(200, 160, 60),
    ];
    for (i, col) in EYES.iter().enumerate() {
        let at = pos2(right.min.x + 86.0 + i as f32 * 52.0, 414.0);
        if ui.swatch(("eyes", i), at, 16.0, *col, h.eyes == i).clicked {
            h.eyes = i;
        }
    }
    if ui
        .button(
            "random",
            Rect::from_min_size(pos2(right.min.x + 60.0, 460.0), vec2(210.0, 44.0)),
            "Random face",
            ButtonKind::Normal,
            true,
        )
        .clicked
    {
        h.jaw = ((h.jaw + 1.0) * 1.7).fract() * 2.0 - 1.0;
        h.hair = (h.hair + 2) % HAIR.len();
    }
    let card = Rect::from_min_size(pos2(right.min.x + 24.0, 530.0), vec2(282.0, 90.0));
    ui.card("lore", card, true);
    ui.paragraph(
        card.min + vec2(16.0, 14.0),
        card.width() - 32.0,
        "Stout folk of the deep halls, slow to trust and slower to forget.",
        "body",
    );
    ui.button(
        "delete",
        Rect::from_min_size(pos2(right.min.x + 90.0, 650.0), vec2(150.0, 36.0)),
        "Delete",
        ButtonKind::Danger,
        true,
    );

    let bottom = 640.0;
    let cx = ui.size().x * 0.5;
    ui.label(
        pos2(cx - 340.0, bottom + 22.0),
        Align2::RIGHT_CENTER,
        "Name",
        "caption",
    );
    let named = ui.text_field(
        "name",
        Rect::from_min_size(pos2(cx - 320.0, bottom), vec2(380.0, 44.0)),
        &mut h.name,
        "Name your character",
        16,
    );
    let ok = h.name.chars().count() >= 3;
    let begin = ui.button(
        "begin",
        Rect::from_min_size(pos2(cx + 90.0, bottom - 6.0), vec2(230.0, 56.0)),
        "Begin",
        ButtonKind::Primary,
        ok,
    );
    begin.clicked || (named.submitted && ok)
}

/// The map of the Suncoast Downs: strokes and names that ink themselves in.
fn draw_map(ui: &SkinUi, book: &engine::ui_skin::Book) {
    let o = book.rect.min.to_vec2();
    let p = |x: f32, y: f32| pos2(x, y) + o;
    let s = |pts: &[(f32, f32)]| pts.iter().map(|&(x, y)| p(x, y)).collect::<Vec<_>>();
    ui.ink_stroke(
        book,
        &s(&[
            (60.0, 610.0),
            (180.0, 603.0),
            (300.0, 620.0),
            (390.0, 648.0),
            (470.0, 700.0),
            (590.0, 738.0),
            (700.0, 760.0),
        ]),
        3.0,
        "ink",
        None,
        0.0,
        2.4,
    );
    ui.ink_stroke(
        book,
        &s(&[
            (70.0, 640.0),
            (190.0, 634.0),
            (310.0, 650.0),
            (400.0, 680.0),
            (480.0, 730.0),
        ]),
        2.0,
        "ink",
        Some((1.0, 6.0)),
        0.2,
        2.2,
    );
    ui.ink_stroke(
        book,
        &s(&[
            (180.0, 560.0),
            (290.0, 505.0),
            (400.0, 470.0),
            (520.0, 440.0),
            (650.0, 420.0),
            (780.0, 385.0),
            (900.0, 330.0),
            (1000.0, 296.0),
            (1100.0, 300.0),
        ]),
        2.5,
        "ink",
        None,
        0.4,
        2.6,
    );
    ui.ink_stroke(
        book,
        &s(&[
            (240.0, 520.0),
            (380.0, 455.0),
            (520.0, 410.0),
            (650.0, 370.0),
            (760.0, 300.0),
            (860.0, 245.0),
            (960.0, 240.0),
        ]),
        2.0,
        "ink",
        Some((10.0, 6.0)),
        0.6,
        2.6,
    );
    ui.ink_stroke(
        book,
        &s(&[
            (430.0, 650.0),
            (500.0, 560.0),
            (560.0, 470.0),
            (600.0, 380.0),
            (640.0, 300.0),
            (690.0, 210.0),
            (720.0, 150.0),
        ]),
        2.0,
        "ink",
        None,
        0.8,
        2.4,
    );
    // The old aqueduct: arches on pillars.
    for i in 0..16 {
        let (x, y) = (560.0 + i as f32 * 32.0, 380.0 - i as f32 * 9.0);
        let st = 1.0 + i as f32 * 0.08;
        ui.ink_stroke(
            book,
            &s(&[(x, y), (x, y + 22.0)]),
            1.5,
            "ink",
            None,
            st,
            0.4,
        );
        ui.ink_stroke(
            book,
            &s(&[(x + 24.0, y - 7.0), (x + 24.0, y + 15.0)]),
            1.5,
            "ink",
            None,
            st,
            0.4,
        );
        ui.ink_stroke(
            book,
            &s(&[(x, y), (x + 12.0, y - 12.0), (x + 24.0, y - 7.0)]),
            1.5,
            "ink",
            None,
            st,
            0.4,
        );
    }
    // The Red Crags.
    for (i, (x, y)) in [
        (880.0, 230.0),
        (930.0, 250.0),
        (980.0, 225.0),
        (1030.0, 260.0),
        (1080.0, 235.0),
        (860.0, 280.0),
        (1120.0, 270.0),
        (960.0, 190.0),
        (1010.0, 200.0),
    ]
    .into_iter()
    .enumerate()
    {
        let st = 1.4 + i as f32 * 0.1;
        ui.ink_stroke(
            book,
            &s(&[(x - 26.0, y + 12.0), (x, y - 16.0), (x + 26.0, y + 12.0)]),
            1.6,
            "ink",
            None,
            st,
            0.5,
        );
        ui.ink_stroke(
            book,
            &s(&[(x - 8.0, y - 6.0), (x - 14.0, y + 8.0)]),
            1.2,
            "ink",
            None,
            st + 0.2,
            0.3,
        );
        ui.ink_stroke(
            book,
            &s(&[(x + 4.0, y - 8.0), (x + 10.0, y + 8.0)]),
            1.2,
            "ink",
            None,
            st + 0.2,
            0.3,
        );
    }
    // Oakhaven wood.
    for (i, (x, y)) in [
        (330.0, 360.0),
        (360.0, 330.0),
        (400.0, 380.0),
        (300.0, 330.0),
        (450.0, 340.0),
    ]
    .into_iter()
    .enumerate()
    {
        let st = 1.2 + i as f32 * 0.1;
        ui.ink_stroke(
            book,
            &s(&[
                (x, y),
                (x + 4.0, y - 12.0),
                (x + 12.0, y - 16.0),
                (x + 20.0, y - 12.0),
                (x + 24.0, y),
            ]),
            1.4,
            "ink",
            None,
            st,
            0.5,
        );
        ui.ink_stroke(
            book,
            &s(&[(x + 12.0, y), (x + 12.0, y + 8.0)]),
            1.4,
            "ink",
            None,
            st + 0.2,
            0.3,
        );
    }
    // The waypost and the warren mouth.
    let ring: Vec<(f32, f32)> = (0..=24)
        .map(|k| {
            let a = k as f32 / 24.0 * std::f32::consts::TAU;
            (760.0 + a.sin() * 26.0, 274.0 + 26.0 - a.cos() * 26.0)
        })
        .collect();
    ui.ink_stroke(book, &s(&ring), 2.5, "ink", None, 1.6, 0.8);
    ui.ink_stroke(
        book,
        &s(&[(748.0, 290.0), (772.0, 290.0)]),
        2.5,
        "ink",
        None,
        2.2,
        0.3,
    );
    ui.ink_stroke(
        book,
        &s(&[(760.0, 276.0), (760.0, 304.0)]),
        2.5,
        "ink",
        None,
        2.3,
        0.3,
    );
    ui.ink_stroke(
        book,
        &s(&[(1040.0, 312.0), (1054.0, 288.0), (1068.0, 312.0)]),
        2.0,
        "ink",
        None,
        2.0,
        0.6,
    );
    ui.ink_stroke(
        book,
        &s(&[(1048.0, 300.0), (1060.0, 300.0)]),
        2.0,
        "ink",
        None,
        2.4,
        0.3,
    );
    // Names.
    ui.ink_label(
        book,
        p(150.0, 600.0),
        Align2::LEFT_BOTTOM,
        "Valenport",
        "ink_place",
        2.2,
        0.0,
    );
    ui.ink_label(
        book,
        p(380.0, 520.0),
        Align2::LEFT_BOTTOM,
        "Suncoast Downs",
        "ink_region",
        2.3,
        0.0,
    );
    ui.ink_label(
        book,
        p(540.0, 350.0),
        Align2::LEFT_BOTTOM,
        "the old aqueduct",
        "ink_small",
        2.4,
        0.0,
    );
    ui.ink_label(
        book,
        p(300.0, 300.0),
        Align2::LEFT_BOTTOM,
        "Oakhaven wood",
        "ink_label",
        2.5,
        0.0,
    );
    ui.ink_label(
        book,
        p(980.0, 190.0),
        Align2::LEFT_BOTTOM,
        "The Red Crags",
        "ink_place",
        2.6,
        0.0,
    );
    ui.ink_label(
        book,
        p(990.0, 350.0),
        Align2::LEFT_BOTTOM,
        "Gnollcrag Warrens",
        "ink_label",
        2.7,
        0.0,
    );
    ui.ink_label(
        book,
        p(700.0, 250.0),
        Align2::LEFT_BOTTOM,
        "waypost",
        "ink_minor",
        2.8,
        0.0,
    );
    ui.ink_mark(book, p(605.0, 405.0), InkMark::Arrow(0.0), 2.9);
    ui.ink_mark(book, p(470.0, 470.0), InkMark::Flame, 3.0);
    ui.ink_label(
        book,
        p(482.0, 475.0),
        Align2::LEFT_CENTER,
        "bound here",
        "ink_small",
        3.0,
        0.0,
    );
    ui.ink_label(
        book,
        p(1000.0, 400.0),
        Align2::LEFT_BOTTOM,
        "Hexers here. Bring Brannoc.",
        "ink_note",
        3.2,
        -4.0,
    );
    ui.ink_label(
        book,
        p(40.0, 60.0),
        Align2::LEFT_BOTTOM,
        "Suncoast Downs",
        "ink_title",
        0.0,
        0.0,
    );
    ui.ink_label(
        book,
        p(40.0, 90.0),
        Align2::LEFT_BOTTOM,
        "Inked where you have walked. Your own notes in red.",
        "ink_small",
        0.1,
        0.0,
    );
    // Compass rose.
    let rose: Vec<(f32, f32)> = (0..=32)
        .map(|k| {
            let a = k as f32 / 32.0 * std::f32::consts::TAU;
            (1270.0 + a.sin() * 44.0, 680.0 - a.cos() * 44.0)
        })
        .collect();
    ui.ink_stroke(book, &s(&rose), 1.5, "ink", None, 0.0, 1.0);
    ui.ink_stroke(
        book,
        &s(&[(1270.0, 628.0), (1270.0, 732.0)]),
        1.5,
        "ink",
        None,
        0.4,
        1.0,
    );
    ui.ink_stroke(
        book,
        &s(&[(1218.0, 680.0), (1322.0, 680.0)]),
        1.5,
        "ink",
        None,
        0.4,
        1.0,
    );
    ui.ink_stroke(
        book,
        &s(&[
            (1270.0, 636.0),
            (1278.0, 666.0),
            (1270.0, 660.0),
            (1262.0, 666.0),
            (1270.0, 636.0),
        ]),
        1.5,
        "ink",
        None,
        0.6,
        0.8,
    );
    ui.ink_label(
        book,
        p(1270.0, 622.0),
        Align2::CENTER_BOTTOM,
        "N",
        "ink_label",
        1.0,
        0.0,
    );
}
