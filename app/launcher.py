
import os

import uvicorn


def main():
    mode = os.getenv("APP_MODE", "api").lower()

    if mode == "gradio":
        from app.demo import demo

        demo.launch(
            server_name="0.0.0.0",
            server_port=int(os.getenv("PORT", "7860")),
        )
        return

    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
