use std::ffi::OsStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    Hop,
    #[default]
    Cruise,
    Soar,
    Apex,
    ApexPlus,
}

impl Profile {
    pub const ALL: [Self; 4] = [Self::Hop, Self::Cruise, Self::Soar, Self::Apex];
    pub const ALL_WITH_PLUS: [Self; 5] = [
        Self::Hop,
        Self::Cruise,
        Self::Soar,
        Self::Apex,
        Self::ApexPlus,
    ];

    pub fn parse(name: &OsStr) -> Result<Self, String> {
        Self::parse_ext(name, false)
    }

    pub fn parse_ext(name: &OsStr, allow_plus: bool) -> Result<Self, String> {
        if allow_plus {
            if let Some(s) = name.to_str() {
                if matches!(s, "apex+" | "apex-plus" | "apex_plus") {
                    return Ok(Self::ApexPlus);
                }
            }
            Self::ALL_WITH_PLUS
                .into_iter()
                .find(|profile| name == OsStr::new(profile.name()))
                .ok_or_else(|| {
                    format!(
                        "unknown mode {:?}; use hop, cruise, soar, apex, or apex+",
                        name
                    )
                })
        } else {
            Self::ALL
                .into_iter()
                .find(|profile| name == OsStr::new(profile.name()))
                .ok_or_else(|| format!("unknown mode {:?}; use hop, cruise, soar, or apex", name))
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Hop => "hop",
            Self::Cruise => "cruise",
            Self::Soar => "soar",
            Self::Apex => "apex",
            Self::ApexPlus => "apex+",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hop => "Hop (fast)",
            Self::Cruise => "Cruise (balanced, default)",
            Self::Soar => "Soar (deep)",
            Self::Apex => "Apex (max 4-engine physical)",
            Self::ApexPlus => "Apex+ (4 physical + Boltz-2 RePaint diffusion)",
        }
    }

    pub const ENGINES: [&'static str; 4] = ["kite3", "qvina2", "gnina", "kite_ga"];
    pub const ENGINES_PLUS: [&'static str; 5] = ["kite3", "qvina2", "gnina", "kite_ga", "kite2"];

    pub fn engines(self) -> &'static [&'static str] {
        match self {
            Self::Hop => &["kite_ga"],
            Self::Cruise => &["qvina2", "kite_ga"],
            Self::Soar => &["qvina2", "gnina", "kite_ga"],
            Self::Apex => &Self::ENGINES,
            Self::ApexPlus => &Self::ENGINES_PLUS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_profiles_preserve_engine_order_and_default() {
        assert_eq!(Profile::default(), Profile::Cruise);
        for (name, expected) in [
            ("hop", &["kite_ga"][..]),
            ("cruise", &["qvina2", "kite_ga"]),
            ("soar", &["qvina2", "gnina", "kite_ga"]),
            ("apex", &Profile::ENGINES),
        ] {
            let profile = Profile::parse(OsStr::new(name)).unwrap();
            assert_eq!(profile.name(), name);
            assert_eq!(profile.engines(), expected);
        }
        assert!(Profile::parse(OsStr::new("apex+")).is_err());
        assert_eq!(
            Profile::parse_ext(OsStr::new("apex+"), true).unwrap(),
            Profile::ApexPlus
        );
    }
}

#[cfg(any(feature = "embedded-cnn", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPoses {
    Top(usize),
    All,
}

#[cfg(any(feature = "embedded-cnn", test))]
impl Default for OutputPoses {
    fn default() -> Self {
        Self::Top(10)
    }
}

#[cfg(any(feature = "embedded-cnn", test))]
impl OutputPoses {
    pub fn parse(value: &OsStr) -> Result<Self, String> {
        if value == "all" {
            return Ok(Self::All);
        }
        value
            .to_str()
            .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|text| text.parse::<usize>().ok())
            .filter(|&count| count > 0)
            .map(Self::Top)
            .ok_or_else(|| {
                format!(
                    "invalid --output-poses value {:?}; use a positive integer or all",
                    value
                )
            })
    }

    pub fn count(self, scored: usize) -> usize {
        match self {
            Self::Top(count) => count.min(scored),
            Self::All => scored,
        }
    }
}
