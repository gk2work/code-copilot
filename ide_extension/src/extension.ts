/**
 * VS Code Extension for DeepSeek Code Completion Assistant
 * Provides inline code completions using local DeepSeek model server
 */

import * as vscode from "vscode";
import axios, { AxiosError } from "axios";

// Configuration interface
interface ExtensionConfig {
  serverUrl: string;
  timeout: number;
  enabledLanguages: string[];
  debounceDelay: number;
}

// Request/Response models matching server API
interface CompletionRequest {
  code: string;
  cursor_position: number;
  language: string;
  file_path?: string;
  context_snippets?: string[];
  max_tokens: number;
  temperature: number;
}

interface CompletionResponse {
  completion: string;
  confidence: number;
  latency_ms: number;
  tokens_generated: number;
  context_used: boolean;
  error?: string;
}

interface HealthStatus {
  status: string;
  model_loaded: boolean;
  memory_usage_mb: number;
  context_retrieval_enabled: boolean;
  uptime_seconds: number;
}

// Telemetry data
interface TelemetryData {
  completionsAccepted: number;
  completionsRejected: number;
  totalRequests: number;
  averageLatency: number;
  lastResetTime: number;
}

/**
 * DeepSeek Inline Completion Provider
 * Implements VS Code's InlineCompletionItemProvider interface
 */
class DeepSeekCompletionProvider
  implements vscode.InlineCompletionItemProvider
{
  private config: ExtensionConfig;
  private debounceTimer: NodeJS.Timeout | null = null;
  private statusBarItem: vscode.StatusBarItem;
  private telemetry: TelemetryData;
  private retryCount = 0;
  private maxRetries = 3;
  private baseRetryDelay = 1000; // 1 second

  constructor(config: ExtensionConfig, statusBarItem: vscode.StatusBarItem) {
    this.config = config;
    this.statusBarItem = statusBarItem;
    this.telemetry = {
      completionsAccepted: 0,
      completionsRejected: 0,
      totalRequests: 0,
      averageLatency: 0,
      lastResetTime: Date.now(),
    };

    // Check server health on initialization
    this.checkServerHealth();
  }

  /**
   * Main completion provider method called by VS Code
   */
  async provideInlineCompletionItems(
    document: vscode.TextDocument,
    position: vscode.Position,
    context: vscode.InlineCompletionContext,
    token: vscode.CancellationToken,
  ): Promise<vscode.InlineCompletionItem[]> {
    // Check if language is enabled
    if (!this.config.enabledLanguages.includes(document.languageId)) {
      return [];
    }

    // Clear existing debounce timer
    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer);
    }

    return new Promise((resolve) => {
      this.debounceTimer = setTimeout(async () => {
        try {
          const code = document.getText();
          const cursorPos = document.offsetAt(position);

          // Request completion from server
          const completion = await this.requestCompletion(
            code,
            cursorPos,
            document.languageId,
            document.fileName,
          );

          if (completion && !token.isCancellationRequested) {
            const item = new vscode.InlineCompletionItem(
              completion,
              new vscode.Range(position, position),
            );

            // Add command to track acceptance
            item.command = {
              command: "deepseek.trackAcceptance",
              title: "Track Completion Acceptance",
            };

            resolve([item]);
          } else {
            resolve([]);
          }
        } catch (error) {
          console.error("Completion request failed:", error);
          this.handleError(error);
          resolve([]);
        }
      }, this.config.debounceDelay);
    });
  }

  /**
   * Send completion request to server with retry logic
   */
  private async requestCompletion(
    code: string,
    cursorPos: number,
    language: string,
    filePath?: string,
  ): Promise<string | null> {
    const request: CompletionRequest = {
      code,
      cursor_position: cursorPos,
      language,
      file_path: filePath,
      max_tokens: 128,
      temperature: 0.2,
    };

    const startTime = Date.now();

    try {
      const response = await axios.post<CompletionResponse>(
        `${this.config.serverUrl}/completions`,
        request,
        {
          timeout: this.config.timeout,
          headers: {
            "Content-Type": "application/json",
          },
        },
      );

      const latency = Date.now() - startTime;
      this.updateTelemetry(latency);
      this.retryCount = 0; // Reset retry count on success

      if (response.data.error) {
        console.error("Server returned error:", response.data.error);
        return null;
      }

      return response.data.completion || null;
    } catch (error) {
      const latency = Date.now() - startTime;
      this.updateTelemetry(latency);

      if (this.retryCount < this.maxRetries) {
        this.retryCount++;
        const delay = this.baseRetryDelay * Math.pow(2, this.retryCount - 1);

        console.log(
          `Retrying request in ${delay}ms (attempt ${this.retryCount}/${this.maxRetries})`,
        );

        await new Promise((resolve) => setTimeout(resolve, delay));
        return this.requestCompletion(code, cursorPos, language, filePath);
      }

      throw error;
    }
  }

  /**
   * Check server health and update status bar
   */
  private async checkServerHealth(): Promise<void> {
    try {
      const response = await axios.get<HealthStatus>(
        `${this.config.serverUrl}/health`,
        { timeout: 5000 },
      );

      if (response.data.status === "healthy" && response.data.model_loaded) {
        this.statusBarItem.text = "$(zap) DeepSeek: Ready";
        this.statusBarItem.color = undefined;
        this.statusBarItem.tooltip = `Server: ${response.data.status}\nMemory: ${response.data.memory_usage_mb.toFixed(1)}MB\nUptime: ${Math.floor(response.data.uptime_seconds / 60)}min`;
      } else {
        this.statusBarItem.text = "$(warning) DeepSeek: Loading";
        this.statusBarItem.color = new vscode.ThemeColor(
          "statusBarItem.warningForeground",
        );
        this.statusBarItem.tooltip = "Model is loading...";
      }
    } catch (error) {
      this.statusBarItem.text = "$(error) DeepSeek: Offline";
      this.statusBarItem.color = new vscode.ThemeColor(
        "statusBarItem.errorForeground",
      );
      this.statusBarItem.tooltip = "Server is offline or unreachable";
      console.error("Health check failed:", error);
    }

    // Schedule next health check
    setTimeout(() => this.checkServerHealth(), 30000); // Check every 30 seconds
  }

  /**
   * Handle errors with user-friendly messages
   */
  private handleError(error: any): void {
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError;

      if (axiosError.code === "ECONNREFUSED") {
        vscode.window.showWarningMessage(
          "DeepSeek server is not running. Please start the server and try again.",
        );
      } else if (axiosError.code === "ETIMEDOUT") {
        vscode.window.showWarningMessage(
          "DeepSeek server request timed out. The server may be overloaded.",
        );
      } else {
        vscode.window.showErrorMessage(
          `DeepSeek completion failed: ${axiosError.message}`,
        );
      }
    } else {
      vscode.window.showErrorMessage(
        `DeepSeek completion failed: ${error.message || "Unknown error"}`,
      );
    }
  }

  /**
   * Update telemetry data
   */
  private updateTelemetry(latency: number): void {
    this.telemetry.totalRequests++;

    // Update average latency using exponential moving average
    const alpha = 0.1;
    this.telemetry.averageLatency =
      this.telemetry.averageLatency * (1 - alpha) + latency * alpha;
  }

  /**
   * Track completion acceptance
   */
  public trackAcceptance(): void {
    this.telemetry.completionsAccepted++;
    console.log(
      `Completion accepted. Acceptance rate: ${this.getAcceptanceRate().toFixed(2)}%`,
    );
  }

  /**
   * Track completion rejection
   */
  public trackRejection(): void {
    this.telemetry.completionsRejected++;
    console.log(
      `Completion rejected. Acceptance rate: ${this.getAcceptanceRate().toFixed(2)}%`,
    );
  }

  /**
   * Get completion acceptance rate
   */
  private getAcceptanceRate(): number {
    const total =
      this.telemetry.completionsAccepted + this.telemetry.completionsRejected;
    return total > 0 ? (this.telemetry.completionsAccepted / total) * 100 : 0;
  }

  /**
   * Get telemetry summary
   */
  public getTelemetry(): TelemetryData {
    return { ...this.telemetry };
  }

  /**
   * Update configuration
   */
  public updateConfig(config: ExtensionConfig): void {
    this.config = config;
  }
}

// Global variables
let completionProvider: DeepSeekCompletionProvider | null = null;
let statusBarItem: vscode.StatusBarItem | null = null;

/**
 * Extension activation function
 */
export function activate(context: vscode.ExtensionContext) {
  console.log("DeepSeek Code Completion Assistant is now active");

  // Load configuration
  const config = loadConfiguration();

  // Create status bar item
  statusBarItem = vscode.window.createStatusBarItem(
    vscode.StatusBarAlignment.Right,
    100,
  );
  statusBarItem.text = "$(loading~spin) DeepSeek: Starting";
  statusBarItem.show();
  context.subscriptions.push(statusBarItem);

  // Create completion provider
  completionProvider = new DeepSeekCompletionProvider(config, statusBarItem);

  // Register inline completion provider
  const disposable = vscode.languages.registerInlineCompletionItemProvider(
    config.enabledLanguages.map((lang) => ({ language: lang })),
    completionProvider,
  );
  context.subscriptions.push(disposable);

  // Register commands
  const toggleCommand = vscode.commands.registerCommand(
    "deepseek.toggleCompletion",
    () => {
      const currentConfig = vscode.workspace.getConfiguration("deepseek");
      const enabled = currentConfig.get<string[]>("enabledLanguages", []);

      if (enabled.length > 0) {
        currentConfig.update(
          "enabledLanguages",
          [],
          vscode.ConfigurationTarget.Global,
        );
        vscode.window.showInformationMessage("DeepSeek completions disabled");
      } else {
        const defaultLanguages = [
          "python",
          "typescript",
          "javascript",
          "java",
          "cpp",
        ];
        currentConfig.update(
          "enabledLanguages",
          defaultLanguages,
          vscode.ConfigurationTarget.Global,
        );
        vscode.window.showInformationMessage("DeepSeek completions enabled");
      }
    },
  );
  context.subscriptions.push(toggleCommand);

  // Register telemetry tracking commands
  const trackAcceptanceCommand = vscode.commands.registerCommand(
    "deepseek.trackAcceptance",
    () => {
      if (completionProvider) {
        completionProvider.trackAcceptance();
      }
    },
  );
  context.subscriptions.push(trackAcceptanceCommand);

  // Register key bindings for acceptance/rejection tracking
  const acceptCommand = vscode.commands.registerCommand(
    "deepseek.acceptCompletion",
    () => {
      if (completionProvider) {
        completionProvider.trackAcceptance();
      }
      // Execute default Tab behavior
      vscode.commands.executeCommand("acceptSelectedSuggestion");
    },
  );
  context.subscriptions.push(acceptCommand);

  const rejectCommand = vscode.commands.registerCommand(
    "deepseek.rejectCompletion",
    () => {
      if (completionProvider) {
        completionProvider.trackRejection();
      }
      // Execute default Escape behavior
      vscode.commands.executeCommand("hideSuggestWidget");
    },
  );
  context.subscriptions.push(rejectCommand);

  // Listen for configuration changes
  const configChangeListener = vscode.workspace.onDidChangeConfiguration(
    (event) => {
      if (event.affectsConfiguration("deepseek")) {
        const newConfig = loadConfiguration();
        if (completionProvider) {
          completionProvider.updateConfig(newConfig);
        }
        console.log("DeepSeek configuration updated");
      }
    },
  );
  context.subscriptions.push(configChangeListener);

  // Log telemetry periodically
  const telemetryInterval = setInterval(() => {
    if (completionProvider) {
      const telemetry = completionProvider.getTelemetry();
      console.log("DeepSeek Telemetry:", {
        acceptanceRate:
          telemetry.completionsAccepted + telemetry.completionsRejected > 0
            ? (
                (telemetry.completionsAccepted /
                  (telemetry.completionsAccepted +
                    telemetry.completionsRejected)) *
                100
              ).toFixed(2) + "%"
            : "N/A",
        totalRequests: telemetry.totalRequests,
        averageLatency: telemetry.averageLatency.toFixed(0) + "ms",
      });
    }
  }, 300000); // Log every 5 minutes

  context.subscriptions.push({
    dispose: () => clearInterval(telemetryInterval),
  });

  console.log("DeepSeek Code Completion Assistant activated successfully");
}

/**
 * Extension deactivation function
 */
export function deactivate() {
  console.log("DeepSeek Code Completion Assistant is now deactivated");

  // Log final telemetry
  if (completionProvider) {
    const telemetry = completionProvider.getTelemetry();
    console.log("Final DeepSeek Telemetry:", telemetry);
  }

  // Clean up
  completionProvider = null;
  statusBarItem = null;
}

/**
 * Load extension configuration from VS Code settings
 */
function loadConfiguration(): ExtensionConfig {
  const config = vscode.workspace.getConfiguration("deepseek");

  return {
    serverUrl: config.get<string>("serverUrl", "http://localhost:8000"),
    timeout: config.get<number>("timeout", 3000),
    enabledLanguages: config.get<string[]>("enabledLanguages", [
      "python",
      "typescript",
      "javascript",
      "java",
      "cpp",
    ]),
    debounceDelay: config.get<number>("debounceDelay", 300),
  };
}
