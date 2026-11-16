A new feature named `llm-visual-explainer` has been requested, its Goal is to visually explain the user in the best way possible how an LLM works.
- This feature requires a FrontEnd application where the user inputs the text prompt, that prompt is then sent to the corresponding uvicorn FastApi server endpoint, then animated visual widgets show to the user in realtime how the text prompt is transformed into the units the LLM understands and so on with all other inner steps the LLM has to do to finally respond to the user and properly display the response output. This response output may be in a streamed fashion.
- The previous requirement implies support in the uvicorn FastApi app to publish the necessary messages to the FrontEnd on what the LLM processes are being done and what are their values. May be using websockets or a better approach. This messages communication may be unilateral, FrontEnd only hears/subscribes for messages.
- As this LLM is too small (capstone or gpt2 variants), the LLM inner processes may be way too fast and as the FrontEnd shows those received messages from Api, they may happen so fast the user hardly notice what's happening. For that the FrontEnd may require to handle those messages in a queued fashion, so they are displayed at a slow/convenient pace and with animated widgets. Bottom line: the request is sent, the LLM starts processing and sending messages to the FrontEnd. The FrontEnd captures those messages in a queue to be processed, so no message is lost. As soon as the first message reaches the queue, that queue starts being processed. So for most times if not all, the LLM and its backend will finish before the FrontEnd and that's fine.
- The FrontEnd should properly arrange in a well distributed layout and with beautiful styles and themes (Dark & Light) all the required widgets for this "user explanation". Once a widget is displayed/filled, stays for this run, so the user sees all of them without loosing any processed view.
- One important item to also visualize is the LLM layers & its weights, so a proper widget should accomplish that.

As reference some UI brainstorming ideas had been created:
- _bmad-output/brainstorm-llm-visual-explainer/brainstorm.html
- _bmad-output/brainstorm-llm-visual-explainer/widgets.html
- _bmad-output/brainstorm-llm-visual-explainer/hybrid.html (This may be the preferred visualization)

The FrontEnd may be created as a React + Vite + TS application where each widget is a component
