pub mod oven;
pub mod params;
pub mod result;
pub mod stack;

pub mod prelude {
    pub mod v1 {
        pub use crate::oven::{Oven, DEFAULT_MAX_INSTRUCTIONS, DEFAULT_TCG_BUFFER_SIZE};
        pub use crate::params::Parameters;
        pub use crate::result::Result;
        pub use crate::stack::Stack;

        // forward exports
        pub use unicorn_engine::RegisterX86;
    }
}
