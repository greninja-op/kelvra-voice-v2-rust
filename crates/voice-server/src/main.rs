//! `kelvra-voice`: entry point (port of `main.py`).

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let cfg = voice_config::Config::from_env();
    println!("{}", voice_server::banner(&cfg));
    voice_server::serve(cfg).await
}
