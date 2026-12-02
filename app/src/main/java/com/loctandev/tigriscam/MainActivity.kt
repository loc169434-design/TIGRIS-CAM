package com.loctandev.tigriscam

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.loctandev.tigriscam.ui.theme.TIGRISCAMTheme

class MainActivity : ComponentActivity() {
    private val container by lazy {
        (application as TigrisApplication).container
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            TIGRISCAMTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    TigrisCamPlaceholderScreen(
                        appName = container.applicationContext.getString(R.string.app_name),
                        modifier = Modifier.padding(innerPadding)
                    )
                }
            }
        }
    }
}

@Composable
fun TigrisCamPlaceholderScreen(appName: String, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center
    ) {
        Text(text = appName)
    }
}

@Preview(showBackground = true)
@Composable
fun TigrisCamPlaceholderPreview() {
    TIGRISCAMTheme {
        TigrisCamPlaceholderScreen(appName = "TIGRIS CAM")
    }
}
