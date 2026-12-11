
import gradio as gr

from app.model import ModelService


model_service = ModelService()


def generate_demo(age_group: str, seed: int, n_images: int):
    images = model_service.generate(
        age_group=age_group,
        seed=int(seed),
        n_images=int(n_images),
    )
    return images, (
        "SYNTHETIC IMAGE - NOT A REAL PERSON. "
        "This demo is for educational research only."
    )


with gr.Blocks(title="The Mirror That Lies") as demo:
    gr.Markdown(
        "# The Mirror That Lies\n"
        "Generate a synthetic face with the Stage 2 DCGAN.\n\n"
        "**All outputs are synthetic and do not represent a real person.**"
    )

    with gr.Row():
        age_group = gr.Dropdown(
            choices=["<35", "35+"],
            value="<35",
            label="Age group condition",
        )
        seed = gr.Number(
            value=42,
            precision=0,
            label="Seed",
        )
        n_images = gr.Slider(
            minimum=1,
            maximum=4,
            value=1,
            step=1,
            label="Number of images",
        )

    generate_button = gr.Button("Generate")
    gallery = gr.Gallery(
        label="Synthetic outputs",
        columns=2,
        height="auto",
    )
    warning = gr.Markdown(
        "**SYNTHETIC IMAGE - NOT A REAL PERSON**"
    )

    generate_button.click(
        fn=generate_demo,
        inputs=[age_group, seed, n_images],
        outputs=[gallery, warning],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
    )
