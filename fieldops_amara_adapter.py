"""Adapter to connect Amara with FieldOps workflows."""

from main_enhanced import EnhancedAIBot


class FieldOpsAmaraAdapter:
    def __init__(self, model: str = "mistral"):
        self.bot = EnhancedAIBot(model=model)

    def technician_troubleshooting(self, asset_code: str, issue: str, notes: str = ""):
        prompt = f'''
You are Amara inside FieldOps.
A technician needs troubleshooting help.

Asset: {asset_code}
Issue: {issue}
Notes: {notes}

Give clear field-safe steps, mention what evidence to capture,
and say when to escalate to a manager.
'''
        return self.bot.process_user_input(prompt)

    def executive_summary(self, metrics: dict):
        prompt = f'''
Create an executive FieldOps summary from these metrics:
{metrics}

Include risks, wins, recommended actions, and what to watch next.
'''
        return self.bot.process_user_input(prompt)

    def customer_update(self, project_name: str, status: str, risks: str = ""):
        prompt = f'''
Draft a customer-safe project update.

Project: {project_name}
Status: {status}
Risks: {risks}

Be professional, clear, calm, and avoid internal-only details.
'''
        return self.bot.process_user_input(prompt)
