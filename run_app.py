import ai_image_detector

# Launch without sharing to avoid API issues
demo = ai_image_detector.build_interface()
demo.launch(
    server_name="127.0.0.1",
    server_port=7869,
    share=True,
    show_error=True,
)