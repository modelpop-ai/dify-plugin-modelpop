from dify_plugin import DifyPluginEnv, Plugin

# Async video renders can queue for several minutes; allow up to 600s per invocation
# and return the task_id cleanly if a long-running clip is still processing.
plugin = Plugin(DifyPluginEnv(MAX_REQUEST_TIMEOUT=600))

if __name__ == "__main__":
    plugin.run()
