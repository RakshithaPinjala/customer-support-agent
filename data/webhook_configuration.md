## Creating a Webhook
Navigate to Developer Settings.
Select Webhooks.
Create a new endpoint.
Save configuration.

## Endpoint Requirements
Endpoints must:
Support HTTPS
Return HTTP 200 responses
Process requests within 10 seconds

## Retry Behavior
Failed webhook deliveries are retried automatically.

## Signature Validation
Validate webhook signatures to ensure request authenticity.